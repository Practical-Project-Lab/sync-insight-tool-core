"""Decision extraction (LLM) over messages past each session's watermark, in GLOBAL time order across sessions.

window : <= 45k chars of new messages (+6 messages of context before the watermark)
per window: the extractor sees the 120 most recent active decisions of ALL scopes and labels each extracted decision
  new | supersedes:<ID> | duplicate:<ID>. Every decision must carry a verbatim quote (20~150 chars) of a new message in the
  window; decisions whose quote is not found are rejected (ops_log 'quote_rejected'). supersedes links start 'pending'
  and are confirmed later (supersede.confirm). The watermark moves only after a window succeeded.
"""
import json
from ..llm import llm, norm, now

PROMPT = """너는 대화 기록에서 '결정'만 추출하는 도구다. JSON만 출력하라.
추출 대상: 앞으로의 작업 방식·규칙·설계·채택/폐기·선호에 관한 결정. 진행 보고·수치 결과·질문은 제외. 최대 8개.
**[#번호]가 {wm}보다 큰 메시지에서만** 추출하라. 그 이하 번호는 맥락 참고용이다.
이 구간의 범위(scope)는 {scope} 이다.

각 항목:
- decision: 결정 한 문장
- reason / alternatives: 원문에 없으면 ""
- msg_seq: 근거 메시지 번호
- quote: 그 메시지에서 **그대로 복사한** 연속 구간 20~150자
- relation: 아래 기존 활성 결정(**모든 scope**, [scope] 표시)과 비교해 "new" | "supersedes:<ID>" | "duplicate:<ID>".
  scope 표시가 달라도 같은 내용이면 duplicate, 같은 사안을 바꾸면 supersedes다.
출력: {{"decisions":[...]}}

## 기존 활성 결정 (ID [scope] 내용, 최근 순)
{active}

## 대화 (세션 {sid}, {span})
{transcript}
"""

def build_windows(con, window=45_000, per_msg=2_500, ctx=6):
    ws = []
    for sid, wm, scope in con.execute('SELECT session_id, extracted_upto, project FROM sessions').fetchall():
        msgs = con.execute('SELECT seq, role, ts, content FROM messages WHERE session_id=? ORDER BY seq', (sid,)).fetchall()
        new = [m for m in msgs if m[0] > wm]
        if not new: continue
        cur, size, base = [m for m in msgs if wm - ctx < m[0] <= wm], 0, wm
        for m in new:
            l = min(len(m[3]), per_msg) + 40
            if size + l > window and any(x[0] > base for x in cur):
                ws.append((sid, scope, base, cur)); base = cur[-1][0]; cur, size = [], 0
            cur.append(m); size += l
        if cur: ws.append((sid, scope, base, cur))
    return sorted(ws, key=lambda w: next((m[2] for m in w[3] if m[0] > w[2] and m[2]), '9999'))

def _next_id(con):
    r = con.execute("SELECT max(CAST(substr(decision_id, 3) AS INTEGER)) FROM decisions").fetchone()[0]
    return (r or 0) + 1

def extract(con, step, per_msg=2_500, log=print):
    st = dict(windows=0, extracted=0, verified=0, rejected=0, new=0, supersedes=0, duplicate=0, skipped_old_seq=0)
    wins = build_windows(con)
    for k, (sid, scope, base, w) in enumerate(wins, 1):
        new_msgs = [m for m in w if m[0] > base]
        wid = con.execute('INSERT INTO windows(session_id,from_seq,to_seq,first_ts,step,scope) VALUES (?,?,?,?,?,?)',
                          (sid, new_msgs[0][0], w[-1][0], new_msgs[0][2], step, scope)).lastrowid
        active = con.execute("SELECT decision_id, scope, decision FROM decisions WHERE status IN ('active','pending') ORDER BY decided_at DESC LIMIT 120").fetchall()
        res, _ = llm(PROMPT.format(wm=base, scope=scope, active='\n'.join(f'{a} [{s}] {d}' for a, s, d in active) or '(없음)', sid=sid[:8],
                                   span=f'#{w[0][0]}~#{w[-1][0]}',
                                   transcript='\n'.join(f'[#{s} {r} {(t or "")[:16]}] {x[:per_msg]}' for s, r, t, x in w)), f'extract_s{step}', keys={'decisions': [{'decision': str, 'quote': str, 'msg_seq': int}]})
        st['windows'] += 1
        by_seq = {m[0]: m for m in w}
        for d in res.get('decisions', []) if isinstance(res.get('decisions'), list) else []:
            if not isinstance(d, dict): continue
            st['extracted'] += 1
            seq = d.get('msg_seq')
            if not isinstance(seq, int) or seq <= base: st['skipped_old_seq'] += 1; continue
            q = norm(d.get('quote')); row = by_seq.get(seq)
            if not (row and q and q in norm(row[3])):           # the quote must be verbatim; else look for it in the other new messages
                row = next((m for m in new_msgs if q and q in norm(m[3])), None)
                if not row:
                    st['rejected'] += 1
                    con.execute('INSERT INTO ops_log(ts,op,target,detail) VALUES (?,?,?,?)', (now(), 'quote_rejected', sid, json.dumps(d, ensure_ascii=False)[:600])); continue
                seq = row[0]
            st['verified'] += 1
            rel = str(d.get('relation', 'new'))
            if rel.startswith('duplicate:'):
                st['duplicate'] += 1
                con.execute('INSERT INTO ops_log(ts,op,target,detail) VALUES (?,?,?,?)', (now(), 'duplicate', rel[10:], d.get('decision'))); continue
            did = f'D-{_next_id(con):03d}'; status = 'active'
            tgt = rel.split(':', 1)[1].strip() if rel.startswith('supersedes:') else None
            if tgt and not con.execute('SELECT 1 FROM decisions WHERE decision_id=?', (tgt,)).fetchone(): rel = 'new'   # unknown id: never leave it pending
            if rel.startswith('supersedes:'):
                st['supersedes'] += 1; status = 'pending'
                con.execute('INSERT INTO links VALUES (?,?,?,?,?,?,?,?)', ('decision', did, 'decision', rel.split(':', 1)[1].strip(), 'supersedes', 'extractor', 'pending', f's{step}'))
            else: st['new'] += 1
            con.execute("""INSERT INTO decisions(decision_id,session_id,decision,reason,alternatives,quote,msg_seq,decided_at,status,valid_from,
                           quote_verified,related_refs,scope,phase,step,window_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (did, sid, d.get('decision'), d.get('reason'), d.get('alternatives') if isinstance(d.get('alternatives'), str) else json.dumps(d.get('alternatives'), ensure_ascii=False),
                         d.get('quote'), seq, row[2], status, row[2], 1, '[]', scope, f's{step}', step, wid))
            con.execute('INSERT INTO decisions_fts VALUES (?,?)', (did, d.get('decision') or ''))
        con.execute('UPDATE sessions SET extracted_upto=max(extracted_upto, ?) WHERE session_id=?', (w[-1][0], sid))
        con.commit()
        if k % 10 == 0: log(f'  extract: {k}/{len(wins)} windows, {st["new"] + st["supersedes"]} decisions')
    return st
