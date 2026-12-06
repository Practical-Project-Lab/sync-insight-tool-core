"""Episode store: SQLite tables for episodes built by episodes.py, plus the queries the server needs.

tables : sessions, episodes, tool_calls (L3), modifications, episodes_fts (FTS5 trigram, BM25), ingest_state
(stores built before the AST removal are migrated on connect: the ast table and the symbols column are dropped)
ingest(): transcripts whose content hash changed are rebuilt (a session that grew is replaced as a whole).
"""
import os, base64, json, sqlite3, time
from concurrent.futures import ThreadPoolExecutor

from . import episodes as EP

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, agent TEXT, repo_id TEXT, transcript_path TEXT,
  t_start TEXT, t_end TEXT, episodes INTEGER, compactions TEXT, model_changes TEXT, ingested_at TEXT);
CREATE TABLE IF NOT EXISTS episodes (episode_id TEXT PRIMARY KEY, session_id TEXT, n INTEGER, repo_id TEXT, project_path TEXT,
  agent TEXT, model TEXT, t_start TEXT, t_end TEXT, category TEXT, request TEXT, final_reply TEXT, summary TEXT,
  files TEXT, tools TEXT, body TEXT, ingested_at TEXT);
CREATE INDEX IF NOT EXISTS ep_time ON episodes(t_start);
CREATE INDEX IF NOT EXISTS ep_session ON episodes(session_id);
CREATE TABLE IF NOT EXISTS tool_calls (episode_id TEXT, idx INTEGER, seq INTEGER, ts TEXT, tool TEXT, is_mcp INTEGER,
  input TEXT, input_truncated INTEGER, input_truncated_fields TEXT, is_error INTEGER, content TEXT, content_truncated INTEGER,
  PRIMARY KEY (episode_id, idx));
CREATE TABLE IF NOT EXISTS modifications (episode_id TEXT, idx INTEGER, seq INTEGER, ts TEXT, kind TEXT, file TEXT, command TEXT,
  attempt INTEGER, outcome TEXT, error TEXT, PRIMARY KEY (episode_id, idx));
CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(episode_id UNINDEXED, request, final_reply, summary, files, tools,
  tokenize='trigram');
CREATE TABLE IF NOT EXISTS ingest_state (transcript_path TEXT PRIMARY KEY, raw_hash TEXT, session_id TEXT, ingested_at TEXT);
"""

def connect(path):
    if os.path.dirname(path): os.makedirs(os.path.dirname(path), exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False, timeout=30)
    if 'symbols' in [r[1] for r in con.execute('PRAGMA table_info(episodes)')]: _migrate_no_ast(con)
    con.executescript(SCHEMA); return con

def _migrate_no_ast(con):
    """older stores: drop the AST table, the symbols column and rebuild the FTS index without it"""
    con.executescript('DROP TABLE IF EXISTS ast; DROP TABLE IF EXISTS episodes_fts; ALTER TABLE episodes DROP COLUMN symbols;')
    for line in SCHEMA.split(';'):
        if 'episodes_fts' in line: con.execute(line)
    con.execute('INSERT INTO episodes_fts SELECT episode_id, request, final_reply, coalesce(summary, \'\'), files, tools FROM episodes')
    for eid, body in con.execute('SELECT episode_id, body FROM episodes').fetchall():
        b = json.loads(body)
        if 'ast' in b: b.pop('ast'); con.execute('UPDATE episodes SET body=? WHERE episode_id=?', (json.dumps(b, ensure_ascii=False), eid))
    con.commit()

def _drop_episode(con, eid):
    for t in ('episodes', 'tool_calls', 'modifications'): con.execute(f'DELETE FROM {t} WHERE episode_id=?', (eid,))
    con.execute('DELETE FROM episodes_fts WHERE episode_id=?', (eid,))

def put(con, session, eps):
    """replace one session and its episodes."""
    now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    for (eid,) in con.execute('SELECT episode_id FROM episodes WHERE session_id=?', (session['session_id'],)).fetchall(): _drop_episode(con, eid)
    con.execute('INSERT OR REPLACE INTO sessions VALUES (?,?,?,?,?,?,?,?,?,?)',
                (session['session_id'], session['agent'], session.get('repo_id'), session.get('transcript_path'), session['time']['start'],
                 session['time']['end'], session['episodes'], json.dumps(session['compactions']), json.dumps(session['model_changes']), now))
    for e in eps:
        L1 = e['messages']['L1']; items = e['messages']['L3']['items']
        files = sorted({m['file'] for m in e['modifications'] if m.get('file')})
        tools = sorted({x['tool'] for x in items})
        body = dict(e); body['messages'] = {'L1': L1, 'L2': e['messages']['L2']}      # L3 lives in tool_calls
        cat = (e.get('category') or {}).get('code')
        con.execute('INSERT INTO episodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (e['episode_id'], e['session_id'], int(e['episode_id'].rsplit('#', 1)[1]), e['project']['repo_id'], e['project']['path'],
                     e['source']['agent'], e['source']['model'], e['time']['start'], e['time']['end'], cat, L1['request'], L1['final_reply'],
                     L1.get('summary'), ' '.join(files), ' '.join(tools), json.dumps(body, ensure_ascii=False), now))
        con.executemany('INSERT INTO tool_calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                        [(e['episode_id'], i, x['seq'], x['ts'], x['tool'], int(x['is_mcp']), json.dumps(x['input'], ensure_ascii=False),
                          int(x['input_truncated']), json.dumps(x.get('input_truncated_fields', [])), int(x['result']['is_error']),
                          x['result']['content'], int(x['result']['truncated'])) for i, x in enumerate(items)])
        con.executemany('INSERT INTO modifications VALUES (?,?,?,?,?,?,?,?,?,?)',
                        [(e['episode_id'], i, m['seq'], m['ts'], m['kind'], m.get('file'), m.get('command'), m.get('attempt'), m['outcome'], m.get('error'))
                         for i, m in enumerate(e['modifications'])])
        con.execute('INSERT INTO episodes_fts VALUES (?,?,?,?,?,?)',
                    (e['episode_id'], L1['request'], L1['final_reply'], L1.get('summary') or '', ' '.join(files), ' '.join(tools)))

# ---------------------------------------------------------------- read side (used by api/server.py)
def l3(con, eid, offset=0, limit=None):
    total = con.execute('SELECT count(*) FROM tool_calls WHERE episode_id=?', (eid,)).fetchone()[0]
    rows = con.execute('SELECT seq, ts, tool, is_mcp, input, input_truncated, input_truncated_fields, is_error, content, content_truncated '
                       'FROM tool_calls WHERE episode_id=? AND idx>=? ORDER BY idx LIMIT ?', (eid, offset, -1 if limit is None else limit)).fetchall()
    items = []
    for seq, ts, tool, mcp, inp, it, itf, err, content, ct in rows:
        x = {'seq': seq, 'ts': ts, 'tool': tool, 'is_mcp': bool(mcp), 'input': json.loads(inp), 'input_truncated': bool(it),
             'result': {'is_error': bool(err), 'content': content, 'truncated': bool(ct)}}
        if it: x['input_truncated_fields'] = json.loads(itf)
        items.append(x)
    return {'total': total, 'offset': offset, 'items': items}

def decisions_for(dcon, e):
    """v0.6 decision store: decisions of the same session inside the episode's time range."""
    if dcon is None: return []
    rows = dcon.execute("""SELECT decision_id, decision, status, superseded_by, quote FROM decisions
                           WHERE session_id=? AND decided_at BETWEEN ? AND ? AND status<>'abandoned' ORDER BY decided_at""",
                        (e['session_id'], e['time']['start'], e['time']['end'])).fetchall()
    return [dict(zip(('id', 'text', 'status', 'superseded_by', 'quote'), r)) for r in rows]

def episode(con, eid, detail=('L1',), l3_offset=0, l3_limit=50, dcon=None):
    r = con.execute('SELECT body FROM episodes WHERE episode_id=?', (eid,)).fetchone()
    if not r: return None
    e = json.loads(r[0]); full = e.pop('messages'); m = {}
    if 'L1' in detail: m['L1'] = dict(full['L1'], decisions=decisions_for(dcon, e))
    if 'L2' in detail: m['L2'] = full['L2']
    if 'L3' in detail: m['L3'] = l3(con, eid, l3_offset, l3_limit)
    e['messages'] = m
    return e

def enc_cursor(n): return base64.urlsafe_b64encode(str(n).encode()).decode()
def dec_cursor(c):
    try: return int(base64.urlsafe_b64decode(c.encode()).decode()) if c else 0
    except Exception: raise ValueError('bad cursor')

# ---------------------------------------------------------------- ingest (used by pipeline.update)
def _hash(path):
    import hashlib
    with open(path, 'rb') as f: return hashlib.sha256(f.read()).hexdigest()

def ingest(con, files, scope_of=None, summaries=False, workers=6, log=print):
    """files: transcript paths. scope_of(path) -> project name stored as repo_id. Unchanged files are skipped."""
    have = dict(con.execute('SELECT transcript_path, raw_hash FROM ingest_state'))
    todo = [(f, h) for f in files for h in [_hash(f)] if have.get(f) != h]
    def work(fh):
        f, h = fh
        out = EP.build(f, scope_of(f) if scope_of else None, with_session=True)
        if summaries and out['episodes']: EP.add_l1(out['episodes'])
        return f, h, out
    n = 0
    with ThreadPoolExecutor(workers) as ex:
        for k, (f, h, out) in enumerate(ex.map(work, todo), 1):
            put(con, out['session'], out['episodes']); n += len(out['episodes'])
            con.execute('INSERT OR REPLACE INTO ingest_state VALUES (?,?,?,?)', (f, h, out['session']['session_id'], time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
            con.commit()
            if k % 20 == 0: log(f'  episodes: {k}/{len(todo)} transcripts, {n} episodes')
    return {'transcripts_changed': len(todo), 'transcripts_unchanged': len(files) - len(todo), 'episodes_written': n}

def stats(con):
    return {'sessions': con.execute('SELECT count(*) FROM sessions').fetchone()[0],
            'episodes': con.execute('SELECT count(*) FROM episodes').fetchone()[0],
            'summarized': con.execute('SELECT count(*) FROM episodes WHERE summary IS NOT NULL').fetchone()[0],
            'by_agent': dict(con.execute('SELECT agent, count(*) FROM episodes GROUP BY agent').fetchall())}
