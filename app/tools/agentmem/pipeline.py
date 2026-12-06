"""One lifecycle run (`agentmem update`). Every stage is incremental and safe to re-run after a stop:
watermarks (extraction), judged-pair tables (dedup), done-lists (why), content hashes (ingest).

  1 ingest     transcripts -> decision store sessions/messages (scope from [[projects]] rules)          no LLM*
  2 episodes   transcripts -> episode store (L1 summaries + category when episodes.summaries = true)     LLM
  3 extract    new messages -> decisions with verbatim quotes, in global time order                     LLM
  4 compete    extractor links confirmed first; then active decisions of a scope that answer the same       LLM
               question differently -> supersede links (or a conflict issue for a human)
  5 confirm    pending supersede links judged pair by pair (+ time order); stale conflicts closed          LLM
  6 dedup      near-duplicate decisions merged into clusters (needs dense)                               LLM
  7 why        reason / rejected alternatives backfilled from the source conversation (quote-checked)    LLM
  8 files      decision <-> file links (edits in the decision's episode, mentions)                       no LLM
  9 index      dense embeddings for decisions and episodes (so `serve` starts fast)                      no LLM
  * scope.fallback = "llm" votes once per new session.

layout = "per_project" (default): every transcript is routed to its project first (routes.json in the root data dir keeps
the answer, so a session never moves), then the nine stages run once per project inside <data>/<project>/. Decisions are
compared (compete / confirm / dedup) only inside one project. `agentmem split` turns a single-layout store into folders.
"""
import hashlib, json, os, shutil, sqlite3, time
from . import episode_store as ES, transcripts as T
from .decisions import store as DS, extract as EX, supersede as SU, dedup as DD, why as WY, files as FL
from .llm import SPENT, now

STAGES = ['ingest', 'episodes', 'extract', 'compete', 'confirm', 'dedup', 'why', 'files', 'index']

# ---------------------------------------------------------------- routing (per-project layout)
def _routes(cfg):
    p = cfg.root('routes.json')
    return json.load(open(p)) if os.path.exists(p) else {}

def route(cfg, files, llm_ok=True, log=print):
    """{project: [files]}. Known paths keep their project; new ones get [[projects]] match / scope.fallback
    (llm_ok=False: a fallback that needs the LLM is reported as '(llm)' and not saved). Empty transcripts are skipped."""
    routes = _routes(cfg); groups = {}; changed = False
    for f in files:
        name = routes.get(f)
        if name is None:
            t = T.read(f)
            if not t['messages']: continue
            if not llm_ok and not T.match_project(cfg, t['cwd']) and cfg['scope']['fallback'] == 'llm': name = '(llm)'
            else:
                name, _ = DS.scope_for(cfg, t); routes[f] = name; changed = True
        groups.setdefault(name, []).append(f)
    if changed and llm_ok:
        os.makedirs(cfg.root(), exist_ok=True); tmp = cfg.root('routes.json.tmp'); json.dump(routes, open(tmp, 'w'), ensure_ascii=False, indent=0); os.replace(tmp, cfg.root('routes.json'))
    return groups

def _check_layout(cfg):
    if cfg.legacy_single():
        raise SystemExit(f'{cfg.root()} holds a single-folder store (decisions.db at the top). Run `agentmem split` to move it into '
                         'one folder per project, or set [data] layout = "single".')

def plan(cfg):
    """no LLM, no writes: what an update would process"""
    files = T.find(cfg)
    if not cfg.per_project: return _plan(cfg, files)
    _check_layout(cfg)
    per = {name: _plan(cfg.for_project(name) if name != '(llm)' else cfg, fs) for name, fs in route(cfg, files, llm_ok=False).items()}
    tot = lambda k: sum(v[k] for v in per.values())
    return {'transcripts': len(files), 'new_or_changed': tot('new_or_changed'), 'new_text_chars': tot('new_text_chars'),
            'extract_windows_approx': tot('extract_windows_approx'), 'sources': [s['path'] for s in cfg['sources']],
            'projects': {k: {kk: v[kk] for kk in ('transcripts', 'new_or_changed', 'extract_windows_approx')} for k, v in per.items()}}

def _plan(cfg, files):
    dpath = cfg.p('decisions.db')
    con = sqlite3.connect(dpath) if os.path.exists(dpath) else None
    have = dict(con.execute('SELECT raw_path, raw_hash FROM sessions')) if con else {}
    import hashlib
    changed = [f for f in files if have.get(f) != hashlib.sha256(open(f, 'rb').read()).hexdigest()]
    chars = wins = 0
    for f in changed:                                 # windows never span sessions
        t = T.read(f)
        stored = con.execute('SELECT role, ts, content FROM messages WHERE session_id=? ORDER BY seq', (t['session_id'],)).fetchall() if con else []
        done = DS.diverge(stored, t['messages'])          # same point ingest re-extracts from (a rewound tail counts)
        c = sum(min(len(m[2]), 2500) + 40 for m in t['messages'][done:]); chars += c; wins += -(-c // 45_000)
    return {'transcripts': len(files), 'new_or_changed': len(changed), 'new_text_chars': chars,
            'extract_windows_approx': wins, 'sources': [s['path'] for s in cfg['sources']]}

def update(cfg, stages=None, log=print):
    """-> (step, report). per_project: step / report per project, plus report['total']"""
    if not cfg.per_project: return _update(cfg, T.find(cfg), stages, log)
    _check_layout(cfg)
    t0, spent0 = time.time(), SPENT[0]
    groups = route(cfg, T.find(cfg), log=log); steps, R = {}, {}
    for name in sorted(groups):
        log(f'=== project {name}: {len(groups[name])} transcripts -> {cfg.for_project(name).p()}')
        steps[name], R[name] = _update(cfg.for_project(name), groups[name], stages, log)
    R['total'] = {'projects': len(groups), 'secs': round(time.time() - t0), 'cost_usd': round(SPENT[0] - spent0, 4)}
    return steps, R

def _update(cfg, files, stages=None, log=print):
    from .config import setup_dense
    stages = stages or STAGES
    os.makedirs(cfg.p(), exist_ok=True)
    con = DS.connect(cfg.p('decisions.db')); econ = ES.connect(cfg.p('episodes.db'))
    step = (con.execute('SELECT max(step) FROM runs').fetchone()[0] or 0) + 1
    con.execute('INSERT INTO runs VALUES (?,?,?,?)', (step, now(), None, '{}')); con.commit()
    R, t0, spent0 = {}, time.time(), SPENT[0]
    D = setup_dense(cfg) if any(s in stages for s in ('compete', 'dedup', 'index')) else None
    log(f'step {step}: {len(files)} transcripts, stages {",".join(stages)}, dense={"on" if D else "off"}')
    def stage(name, fn):
        if name not in stages: return
        s0, c0 = time.time(), SPENT[0]
        log(f'[{name}] ...')
        R[name] = fn(); R[name] = dict(R[name], secs=round(time.time() - s0), cost_usd=round(SPENT[0] - c0, 4))
        log(f'[{name}] {json.dumps(R[name], ensure_ascii=False)}')
        con.execute('UPDATE runs SET stages=? WHERE step=?', (json.dumps(R, ensure_ascii=False), step)); con.commit()
    stage('ingest', lambda: DS.ingest(con, cfg, files, log, scope_of=(lambda f: cfg.project) if cfg.project else None))
    scope_by_path = dict(con.execute('SELECT raw_path, project FROM sessions'))
    stage('episodes', lambda: ES.ingest(econ, files, scope_by_path.get, cfg['episodes']['summaries'], log=log))
    stage('extract', lambda: EX.extract(con, step, log=log))
    dec_idx = (lambda: D.Index(cfg.p('dense.pt'), 'decisions').sync(D.decision_rows(con), log=log)) if D else (lambda: None)
    def compete():
        pre = SU.confirm(con, step)                   # extractor links first, so replaced decisions are not compared again
        return dict(SU.competing(con, step, D, dec_idx()), confirmed_before=pre['confirmed'])
    stage('compete', compete)
    stage('confirm', lambda: SU.confirm(con, step))
    stage('dedup', lambda: DD.run(con, D, cfg.p('dense.pt')))
    stage('why', lambda: WY.run(con, log=log))
    stage('files', lambda: FL.build(con, econ))
    def index():
        if D is None: return {'skipped': 'dense retrieval not available'}
        a = D.Index(cfg.p('dense.pt'), 'decisions').sync(D.decision_rows(con), log=log)
        b = D.Index(cfg.p('dense.pt'), 'episodes').sync(D.episode_rows(econ), log=log)
        return {'decisions': len(a.ids), 'episodes': len(b.ids)}
    stage('index', index)
    R['total'] = {'secs': round(time.time() - t0), 'cost_usd': round(SPENT[0] - spent0, 4)}
    con.execute('UPDATE runs SET finished_at=?, stages=? WHERE step=?', (now(), json.dumps(R, ensure_ascii=False), step)); con.commit()
    return step, R

def status(cfg):
    """single layout: one store. per_project: the same fields summed over projects, plus 'projects' with each one"""
    if not cfg.per_project: return _status(cfg)
    per = {name: _status(pc) for name, pc in cfg.stores().items()}
    out = {'data_dir': cfg.root(), 'layout': 'per_project', 'sessions': sum(v.get('sessions', 0) for v in per.values()),
           'by_scope': {k: n for v in per.values() for k, n in v.get('by_scope', {}).items()},
           'open_conflicts': sum(v.get('open_conflicts', 0) for v in per.values()), 'projects': per}
    if cfg.legacy_single(): out['warning'] = 'single-folder store at the top of the data dir: run agentmem split'
    return out

def _status(cfg):
    out = {'data_dir': cfg['data']['dir']}
    if os.path.exists(cfg.p('decisions.db')):
        con = sqlite3.connect(cfg.p('decisions.db'))
        out['decisions'] = dict(con.execute('SELECT status, count(*) FROM decisions GROUP BY status').fetchall())
        out['by_scope'] = dict(con.execute("SELECT scope, count(*) FROM decisions WHERE status='active' GROUP BY scope").fetchall())
        out['sessions'] = con.execute('SELECT count(*) FROM sessions').fetchone()[0]
        out['open_conflicts'] = con.execute("SELECT count(*) FROM issues WHERE state='open'").fetchone()[0]
        out['duplicate_clusters'] = con.execute('SELECT count(DISTINCT canonical_id) FROM dup_of').fetchone()[0]
        last = con.execute('SELECT step, started_at, finished_at, stages FROM runs ORDER BY step DESC LIMIT 1').fetchone()
        if last: out['last_run'] = {'step': last[0], 'started_at': last[1], 'finished_at': last[2], 'total': json.loads(last[3]).get('total')}
    if os.path.exists(cfg.p('episodes.db')): out['episodes'] = ES.stats(ES.connect(cfg.p('episodes.db')))
    return out

# ---------------------------------------------------------------- single folder -> one folder per project
def split(cfg, log=print):
    """move a single-layout store (<data>/decisions.db, episodes.db) into <data>/<project>/. The original files go to
    <data>/_single_backup/. Links / conflicts / duplicate pairs between decisions of different projects are dropped;
    dense.pt is not copied (rebuilt by the next update / serve). No LLM."""
    root = cfg.root(); dsrc, esrc = os.path.join(root, 'decisions.db'), os.path.join(root, 'episodes.db')
    if not os.path.exists(dsrc): raise SystemExit(f'nothing to split: {dsrc} not found')
    src = sqlite3.connect(dsrc)
    names = sorted({p for (p,) in src.execute('SELECT DISTINCT project FROM sessions')} | {s_ for (s_,) in src.execute('SELECT DISTINCT scope FROM decisions')})
    routes = dict(src.execute('SELECT raw_path, project FROM sessions')); src.close()
    out = {}
    for name in names:
        pc = cfg.for_project(name or 'unknown'); dd, ed = pc.p('decisions.db'), pc.p('episodes.db'); os.makedirs(pc.p(), exist_ok=True)
        for path in (dd, ed):
            if os.path.exists(path): raise SystemExit(f'{path} already exists; not overwritten')
        _copy(dsrc, dd); con = sqlite3.connect(dd)
        con.executescript("""
          DELETE FROM sessions WHERE coalesce(project,'') <> :p;
          DELETE FROM messages WHERE session_id NOT IN (SELECT session_id FROM sessions);
          INSERT INTO messages_fts(messages_fts) VALUES ('rebuild');
          DELETE FROM decisions WHERE coalesce(scope,'') <> :p;
          DELETE FROM decisions_fts WHERE decision_id NOT IN (SELECT decision_id FROM decisions);
          DELETE FROM links WHERE (from_type='decision' AND from_id NOT IN (SELECT decision_id FROM decisions))
                               OR (to_type='decision' AND to_id NOT IN (SELECT decision_id FROM decisions));
          DELETE FROM windows WHERE session_id NOT IN (SELECT session_id FROM sessions);
          DELETE FROM why_backfill WHERE decision_id NOT IN (SELECT decision_id FROM decisions);
          DELETE FROM dup_of WHERE decision_id NOT IN (SELECT decision_id FROM decisions) OR canonical_id NOT IN (SELECT decision_id FROM decisions);
          DELETE FROM dedup_judged WHERE a NOT IN (SELECT decision_id FROM decisions) OR b NOT IN (SELECT decision_id FROM decisions);
          DELETE FROM decision_files WHERE decision_id NOT IN (SELECT decision_id FROM decisions);
        """.replace(':p', "'" + (name or '').replace("'", "''") + "'"))
        keep = {d for (d,) in con.execute('SELECT decision_id FROM decisions')}
        for iid, target in con.execute('SELECT id, target FROM issues').fetchall():
            if not set((target or '').split(',')) <= keep: con.execute('DELETE FROM issues WHERE id=?', (iid,))
        con.commit(); con.execute('VACUUM'); out[name] = {'sessions': con.execute('SELECT count(*) FROM sessions').fetchone()[0],
                                                       'decisions': len(keep)}
        con.close()
        if os.path.exists(esrc):
            _copy(esrc, ed); econ = ES.connect(ed)
            sids = [s_ for (s_,) in sqlite3.connect(dd).execute('SELECT session_id FROM sessions')]
            econ.execute('CREATE TEMP TABLE keep (session_id TEXT PRIMARY KEY)'); econ.executemany('INSERT INTO keep VALUES (?)', [(x,) for x in sids])
            econ.executescript("""
              DELETE FROM episodes WHERE session_id NOT IN (SELECT session_id FROM keep);
              DELETE FROM sessions WHERE session_id NOT IN (SELECT session_id FROM keep);
              DELETE FROM tool_calls WHERE episode_id NOT IN (SELECT episode_id FROM episodes);
              DELETE FROM modifications WHERE episode_id NOT IN (SELECT episode_id FROM episodes);
              DELETE FROM episodes_fts WHERE episode_id NOT IN (SELECT episode_id FROM episodes);
              DELETE FROM ingest_state WHERE session_id NOT IN (SELECT session_id FROM keep);""")
            econ.commit(); econ.execute('VACUUM'); out[name]['episodes'] = econ.execute('SELECT count(*) FROM episodes').fetchone()[0]; econ.close()
        log(f'{name}: {out[name]} -> {pc.p()}')
    json.dump(routes, open(cfg.root('routes.json'), 'w'), ensure_ascii=False, indent=0)
    bk = cfg.root('_single_backup'); os.makedirs(bk, exist_ok=True)
    for f in ('decisions.db', 'episodes.db', 'dense.pt', 'decisions.db-wal', 'decisions.db-shm', 'episodes.db-wal', 'episodes.db-shm'):
        if os.path.exists(cfg.root(f)): shutil.move(cfg.root(f), os.path.join(bk, f))
    return {'projects': out, 'backup': bk}

def _copy(a, b):
    s, d = sqlite3.connect(a), sqlite3.connect(b)
    s.backup(d); s.close(); d.close()
