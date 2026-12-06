"""Backfill 'why' (reason + rejected alternatives) for active decisions that lack them, from the source conversation.

Window: messages seq-8 .. seq+4 of the decision's session. Every reason / alternative must come with a verbatim quote that
is a substring of the window (whitespace-normalized), else it is dropped -> no invented reasons. Results go to table
why_backfill (the decisions row is untouched); answer.why_block() merges verified rows into the spec §4 line.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from ..llm import llm, norm, now

PROMPT = """아래는 개발 세션의 일부다. '결정'이 내려진 이유와, 검토했지만 채택하지 않은 대안을 찾아라.
- 대화에 **명시적으로** 나온 것만 쓴다. 추측 금지. 없으면 null / 빈 목록.
- reason: 이 결정을 택한 이유를 한국어 한 문장으로. reason_quote: 그 이유가 나온 대화 원문을 **그대로 복사**(한 문장 이내).
- rejected: 검토했거나 제안됐지만 채택하지 않은 대안. 각 대안을 한국어 짧은 구로 쓰고 quote에 원문을 **그대로 복사**.
  결정 문장에 이미 "A 대신 B"처럼 대안이 나오면 그것도 포함한다.
JSON만 출력: {{"reason":"... 또는 null","reason_quote":"...","rejected":[{{"text":"...","quote":"..."}}]}}

결정: {d}
## 대화 (seq. role: 내용)
{ctx}
"""

def window(con, sid, seq, before=8, after=4, cap=7000):
    rows = con.execute('SELECT seq, role, content FROM messages WHERE session_id=? AND seq BETWEEN ? AND ? ORDER BY seq',
                       (sid, seq - before, seq + after)).fetchall()
    txt = '\n'.join(f'{s}. {r}: {(c or "")[:1500]}' for s, r, c in rows)
    return txt[-cap:] if len(txt) > cap else txt

def one(did, d, ctx):
    """LLM only (no database access: runs in worker threads)"""
    nctx = norm(ctx)
    out, _ = llm(PROMPT.format(d=d, ctx=ctx), 'enrich_why', keys={'reason': (str, type(None))})
    ok = lambda qt: bool(norm(qt)) and len(norm(qt)) >= 6 and norm(qt) in nctx
    reason = out.get('reason') if out.get('reason') not in (None, 'null', '') and ok(out.get('reason_quote')) else None
    rej = [x for x in (out.get('rejected') or []) if isinstance(x, dict) and x.get('text') and ok(x.get('quote'))]
    dropped = (1 if out.get('reason') not in (None, 'null', '') and not reason else 0) + len(out.get('rejected') or []) - len(rej)
    return did, reason, out.get('reason_quote') if reason else None, rej, dropped

def run(con, workers=4, log=print):
    done = {d for (d,) in con.execute('SELECT decision_id FROM why_backfill')}
    todo = [d for (d,) in con.execute("""SELECT decision_id FROM decisions WHERE status='active' AND msg_seq IS NOT NULL AND
             ((reason IS NULL OR length(trim(reason))<=3) OR (alternatives IS NULL OR length(trim(alternatives))<=3 OR alternatives='[]'))""")
            if d not in done]
    st = {'targets': len(todo), 'reason_filled': 0, 'alternatives_filled': 0, 'dropped_unverified': 0, 'failed': 0}
    def safe(job):
        try: return one(*job)
        except Exception as e: log(f'  why: {job[0]} failed: {str(e)[:100]}'); return None
    for i in range(0, len(todo), 100):          # commit every 100 so a stop keeps finished work; the next run resumes
        jobs = []
        for did in todo[i:i + 100]:              # sqlite reads stay on this thread
            d, sid, seq = con.execute('SELECT decision, session_id, msg_seq FROM decisions WHERE decision_id=?', (did,)).fetchone()
            jobs.append((did, d, window(con, sid, seq)))
        with ThreadPoolExecutor(workers) as ex: part = list(ex.map(safe, jobs))
        for r in part:
            if r is None: st['failed'] += 1; continue
            did, reason, rq, rej, dropped = r
            con.execute('INSERT OR REPLACE INTO why_backfill VALUES (?,?,?,?,?,?,?,?)',
                        (did, reason, rq, json.dumps([x['text'] for x in rej], ensure_ascii=False),
                         json.dumps([x['quote'] for x in rej], ensure_ascii=False), 1, dropped, now()))
            st['reason_filled'] += reason is not None; st['alternatives_filled'] += bool(rej); st['dropped_unverified'] += dropped
        con.commit()
    return st
