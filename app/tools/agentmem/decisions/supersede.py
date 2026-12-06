"""Replacement detection between decisions.

competing() : active decisions of one scope are shown together; the LLM groups decisions that give DIFFERENT answers to the
              SAME question: replace (newer changes older) | duplicate | conflict (both look valid -> issue for a human).
              Time order is decided mechanically (decided_at), never by the LLM. Large scopes are cut into topic chunks
              (bge-m3 k-means when dense is available, else consecutive time slices). Only chunks that contain a decision
              of the current step are sent, so each run costs in proportion to what is new.
confirm()   : every pending supersedes link (from extraction or competing) is judged pair by pair; a link also needs
              new.decided_at > old.decided_at. Confirmed -> old.status = superseded, superseded_by = new.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from ..llm import llm, now, parse

COMPETE = """아래는 현재 '활성' 상태인 결정들이다. **같은 질문에 서로 다른 답을 주는** 결정 묶음을 찾아라. JSON만 출력.
- 주제만 비슷하고 서로 보완하는 결정(둘 다 지킬 수 있음)은 묶지 마라.
- 묶음마다 relation: "replace"(나중 결정이 앞 결정을 바꾼 것으로 보임) | "conflict"(동시에 유효한 것처럼 적혀 있으나 양립 불가) | "duplicate"(사실상 같은 결정)
출력: {{"groups":[{{"ids":["D-..","D-.."],"topic":"한 구절","relation":"..."}}]}}

{items}
"""

CONFIRM = """각 쌍에서 '새 결정'이 '이전 결정'을 실제로 대체(이전 결정을 무효화하거나 바꿈)하는지 판정하라. JSON만 출력.
출력: {{"pairs":[{{"new":"D-..","old":"D-..","supersedes":true,"why":"한 문장"}}]}}

{pairs}
"""

MAX_CHUNK = 150

def _chunks(rows, dense_mod=None, idx=None):
    """rows: [(id, scope, decided_at, text)] of one scope -> lists of rows, each <= MAX_CHUNK"""
    if len(rows) <= MAX_CHUNK: return [rows]
    if dense_mod is not None and idx is not None:
        import numpy as np
        pos = {d: i for i, d in enumerate(idx.ids)}
        keep = [r for r in rows if r[0] in pos]
        X = idx.emb.float().numpy()[[pos[r[0]] for r in keep]]
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        def km(I, k, it=30):
            rng = np.random.default_rng(0); C = X[rng.choice(I, k, replace=False)]
            for _ in range(it):
                lab = (X[I] @ C.T).argmax(1)
                for j in range(k):
                    m = X[I][lab == j]
                    if len(m): c = m.sum(0); C[j] = c / np.linalg.norm(c)
            return lab
        def split(I):
            if len(I) <= MAX_CHUNK: return [I]
            k = int(np.ceil(len(I) / (MAX_CHUNK * 0.7))); lab = km(I, k)
            parts = [I[lab == j] for j in range(k) if (lab == j).any()]
            if len(parts) == 1: return [I[i:i + MAX_CHUNK] for i in range(0, len(I), MAX_CHUNK)]
            return [q for p in parts for q in split(p)]
        out = [sorted((keep[i] for i in I), key=lambda r: r[2] or '') for I in split(np.arange(len(keep)))]
        missing = [r for r in rows if r[0] not in pos]
        return out + [missing[i:i + MAX_CHUNK] for i in range(0, len(missing), MAX_CHUNK)]
    return [rows[i:i + MAX_CHUNK] for i in range(0, len(rows), MAX_CHUNK)]

def _compared(con, step):
    """decisions already compared by a finished compete (a failed run marks nothing, so its decisions come back).
    Created on first use from the run log: before this table a run compared only the decisions it created, so a
    decision counts as compared when the compete stage of its own run finished (runs.stages has 'compete')."""
    if not con.execute("SELECT 1 FROM sqlite_master WHERE name='compete_done'").fetchone():
        con.execute('CREATE TABLE compete_done (decision_id TEXT PRIMARY KEY)')
        done_steps = [s for s, js in con.execute('SELECT step, stages FROM runs WHERE step < ?', (step,)) if 'compete' in (json.loads(js or '{}') or {})]
        if done_steps:
            con.execute(f"INSERT OR IGNORE INTO compete_done SELECT decision_id FROM decisions WHERE step IN ({','.join('?' * len(done_steps))})", done_steps)
    return {d for (d,) in con.execute('SELECT decision_id FROM compete_done')}

def competing(con, step, dense_mod=None, idx=None, workers=4):
    st = {'calls': 0, 'groups': 0, 'replace_links': 0, 'duplicate_links': 0, 'conflict_issues': 0}
    calls, when = [], {}
    done = _compared(con, step); compared = set()
    for (sc,) in con.execute("SELECT DISTINCT scope FROM decisions WHERE status='active'").fetchall():
        rows = con.execute("SELECT decision_id, scope, decided_at, decision FROM decisions WHERE status='active' AND scope=? ORDER BY decided_at", (sc,)).fetchall()
        if len(rows) < 2: continue
        when.update({d: at for d, _, at, _ in rows})
        fresh = {r[0] for r in rows} - done                   # not compared yet (this run, or a run that stopped)
        compared |= {r[0] for r in rows}
        calls += [c for c in _chunks(rows, dense_mod, idx) if len(c) >= 2 and fresh & {r[0] for r in c}]
    def one(rows): return llm(COMPETE.format(items='\n'.join(f'{d} [{s}] ({(at or "")[:10]}) {t}' for d, s, at, t in rows)), f'compete_s{step}', keys={'groups': [{'ids': list}]})[0]
    groups = []
    with ThreadPoolExecutor(workers) as ex:
        for res in ex.map(one, calls): groups += [g for g in res.get('groups', []) if isinstance(g, dict)]
    st['calls'] = len(calls)
    for g in groups:
        ids = sorted({i for i in g.get('ids', []) if i in when}, key=lambda i: parse(when[i]) if when[i] else parse('1970-01-01T00:00:00Z'))
        if len(ids) < 2: continue
        st['groups'] += 1; rel = g.get('relation')
        if rel in ('replace', 'duplicate'):
            newest = ids[-1]
            for old in ids[:-1]:
                if con.execute("SELECT 1 FROM links WHERE from_id=? AND to_id=? AND kind='supersedes'", (newest, old)).fetchone(): continue
                con.execute('INSERT INTO links VALUES (?,?,?,?,?,?,?,?)', ('decision', newest, 'decision', old, 'supersedes', f'competing_{rel}', 'pending', f's{step}'))
                st['replace_links' if rel == 'replace' else 'duplicate_links'] += 1
        else:
            con.execute('INSERT INTO issues(kind,target,detail,created_at) VALUES (?,?,?,?)',
                        ('competing_actives', ','.join(ids), json.dumps({'topic': g.get('topic'), 'step': step}, ensure_ascii=False), now()))
            st['conflict_issues'] += 1
    con.executemany('INSERT OR IGNORE INTO compete_done VALUES (?)', [(d,) for d in compared])   # only after every call returned
    con.commit(); return st

def confirm(con, step, batch=40):
    rows = con.execute("""SELECT l.from_id, l.to_id, a.decision, a.quote, b.decision, b.quote, a.decided_at, b.decided_at
                          FROM links l JOIN decisions a ON a.decision_id=l.from_id JOIN decisions b ON b.decision_id=l.to_id
                          WHERE l.kind='supersedes' AND l.status='pending'""").fetchall()
    st = {'pending': len(rows), 'confirmed': 0, 'rejected_llm': 0, 'rejected_time_order': 0, 'unanswered': 0}
    verdict = {}
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        res, _ = llm(CONFIRM.format(pairs='\n\n'.join(f'새 결정 {a}: {ad} (근거: "{aq}")\n이전 결정 {b}: {bd} (근거: "{bq}")'
                                                      for a, b, ad, aq, bd, bq, _, _ in part)), f'confirm_s{step}', keys={'pairs': [dict]})
        verdict.update({(p.get('new'), p.get('old')): p['supersedes'] for p in res['pairs'] if isinstance(p.get('supersedes'), bool)})
    for a, b, _, _, _, _, at, bt in rows:
        if not at or not bt or parse(at) <= parse(bt): st['rejected_time_order'] += 1; status = 'rejected_time'
        elif (a, b) not in verdict:                     # the reply skipped this pair: ask again next run, never "rejected"
            st['unanswered'] += 1; continue
        elif verdict[(a, b)] is True:
            st['confirmed'] += 1; status = 'confirmed'
            con.execute("UPDATE decisions SET status='superseded', superseded_by=?, valid_to=? WHERE decision_id=?", (a, at, b))
        else: st['rejected_llm'] += 1; status = 'rejected'
        con.execute("UPDATE links SET status=? WHERE from_id=? AND to_id=? AND kind='supersedes'", (status, a, b))
    con.execute("""UPDATE decisions SET status='active' WHERE status='pending' AND decision_id NOT IN
                   (SELECT from_id FROM links WHERE kind='supersedes' AND status='pending')""")   # active once all its links are judged
    st['conflicts_closed'] = close_stale_conflicts(con)
    con.commit(); return st

def close_stale_conflicts(con):
    """an open competing_actives issue whose decisions are no longer all active is resolved by a replacement"""
    n = 0
    for iid, target in con.execute("SELECT id, target FROM issues WHERE kind='competing_actives' AND state='open'").fetchall():
        ids = target.split(',')
        act = con.execute(f"SELECT count(*) FROM decisions WHERE status='active' AND decision_id IN ({','.join('?' * len(ids))})", ids).fetchone()[0]
        if act < 2: con.execute("UPDATE issues SET state='resolved_by_supersede' WHERE id=?", (iid,)); n += 1
    return n
