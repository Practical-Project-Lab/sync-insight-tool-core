"""Answering over the decision store: retrieval helpers, supersede chains, duplicate clusters, spec §4 'why', answer v10.

answer() = answer v10 of the research prototype (rag_db): the answerer picks up to 3 candidates and copies evidence
from them, each pick is evidence-checked and verified (VERIFY_V8: the decision must fix the very item the question
asks for), survivors are resolved to their current decision; the primary answer is the best-ranked candidate;
decisions the verifier marks partial are not answers but res['partial_candidates'] (status 'partial_only').
Fails closed to '모름'.
"""
import json, re
from .llm import llm, norm

VERIFY_V8 = """'선택된 결정'이 '질문'이 묻는 바로 그 항목에 답하는지 판정하라. 선택된 결정의 이유·날짜와, 있으면 그 결정이 속한 대체 이력(오래된 것 → 현재)이 함께 주어진다.
1. asked: 질문이 알고 싶어 하는 구체적인 항목을 짧게 적는다 (예: "목표 크기 기준", "기본 실행 방식", "Release 빌드에서 _x 필드 처리").
   질문이 여러 항목을 물으면 모두 적는다.
2. gives: 선택된 결정(이력·이유 포함)이 정하는 것을 짧게 적는다.
3. 판정:
   - answers=true: gives가 asked 항목 중 하나 이상에 대해 값·방식·여부를 직접 정한다. '언제'는 결정 날짜로 답할 수 있다.
     이유·배경을 묻는 질문은 이유가 기록돼 있으면 그것으로 판단하고, 기록이 없어도 질문이 가리키는 바로 그 결정이면 true이고 reason_missing=true.
   - partial=true: asked 항목이 여럿이고 그중 일부만 정할 때.
   - answers=false: 같은 주제·같은 기능이지만 asked 항목이 아닌 다른 것(이웃한 설정, 다른 단계, 상위의 일반 방침, 다른 대상)을 정할 때.
     "관련 있다", "간접적으로 알 수 있다"는 true의 근거가 아니다. asked 항목의 값이 결정에서 읽히지 않으면 false.
JSON만 출력: {{"asked":"...","gives":"...","answers":true 또는 false,"partial":false,"reason_missing":false}}
질문: {q}
선택된 결정: {d}
{hist}"""

GROUNDED_V7 = """아래 후보 결정만 근거로 질문에 답하라. 후보마다 현재 결정, 이유, 있으면 이전 결정(이력)과 중복 결정이 붙어 있다.
- 질문에 답하는 결정을 **모두** 고른다(최대 3개). 같은 대상에 대해 시기마다 다른 결정이 있거나, 질문이 프로젝트·시점을
  특정하지 않아 여러 결정이 각각 답이 되면 모두 고른다. 이력·중복 속 결정도 고를 수 있다.
- 주제만 비슷하고 질문이 묻는 것을 정하지 않는 결정은 고르지 않는다. 하나도 없으면 빈 목록.
- 고른 결정마다, 그 결정 문장(또는 이유)에서 답이 되는 부분을 **그대로 복사**해 evidence에 넣는다(ID·날짜·상태 표시 제외).
JSON만 출력: {{"answers":[{{"id":"D-..","evidence":"..."}}]}}

질문: {q}
## 후보
{cands}
"""

def terms(q):
    toks = re.findall(r'[0-9A-Za-z_.\-/]{3,}|[가-힣]{2,}', q)
    out = []
    for t in toks:
        if re.match(r'[가-힣]', t):
            if len(t) >= 3: out.append(t)
            out += [t[i:i + 3] for i in range(max(0, len(t) - 2))] if len(t) > 3 else []
        else: out.append(t)
    return list(dict.fromkeys(out))

def chain(con, did, pending=False):
    """follow confirmed supersedes; with pending=True also follow not-yet-confirmed supersede links (newest first)."""
    path = [did]
    while True:
        r = con.execute('SELECT status, superseded_by FROM decisions WHERE decision_id=?', (path[-1],)).fetchone()
        nxt = r[1] if r and r[0] == 'superseded' and r[1] else None
        if nxt and (con.execute('SELECT status FROM decisions WHERE decision_id=?', (nxt,)).fetchone() or ['abandoned'])[0] == 'abandoned': nxt = None
        if nxt is None and pending:
            p = con.execute("""SELECT l.from_id FROM links l JOIN decisions d ON d.decision_id=l.from_id
                               WHERE l.kind='supersedes' AND l.status='pending' AND l.to_id=? ORDER BY d.decided_at DESC LIMIT 1""", (path[-1],)).fetchone()
            nxt = p[0] if p else None
        if not nxt or nxt in path or len(path) > 6: return path
        path.append(nxt)

def _has(con, table):
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None

def canon(con, did):
    """near-duplicate cluster key (dup_of.canonical_id); a decision outside any cluster is its own key."""
    if not did or not _has(con, 'dup_of'): return did
    r = con.execute('SELECT canonical_id FROM dup_of WHERE decision_id=?', (did,)).fetchone()
    return r[0] if r else did

def dups(con, did):
    if not _has(con, 'dup_of'): return []
    return [d for (d,) in con.execute('SELECT decision_id FROM dup_of WHERE canonical_id=? AND decision_id!=?', (canon(con, did), did))]

def history(con, did, limit=5):
    """earlier decisions this one replaced (confirmed or pending supersede links, walked backwards), oldest first."""
    seen, todo = [], [did]
    while todo and len(seen) < limit:
        x = todo.pop(0)
        for (p,) in con.execute("""SELECT to_id FROM links WHERE kind='supersedes' AND status IN ('confirmed','pending') AND from_id=?""", (x,)):
            if p not in seen and p != did: seen.append(p); todo.append(p)
    when = dict(con.execute(f"SELECT decision_id, decided_at FROM decisions WHERE decision_id IN ({','.join('?' * len(seen))})", seen)) if seen else {}
    return sorted(seen, key=lambda d: when.get(d) or '')[-limit:]

def resolve(con, did):
    return canon(con, chain(con, did)[-1])

def retrieve(con, q, scope=None, k=5):
    ts = terms(q)
    if not ts: return [], ts
    match = ' OR '.join('"' + t.replace('"', '') + '"' for t in ts)
    sql = """SELECT f.decision_id, bm25(decisions_fts) AS s FROM decisions_fts f JOIN decisions d USING(decision_id)
             WHERE decisions_fts MATCH ? {} ORDER BY s LIMIT ?""".format('AND d.scope=?' if scope else '')
    args = (match, scope, k * 3) if scope else (match, k * 3)
    hits, seen = [], set()
    for did, s in con.execute(sql, args).fetchall():
        cur = chain(con, did)[-1]
        if cur in seen: continue
        seen.add(cur); hits.append((did, cur, round(-s, 2)))
        if len(hits) >= k: break
    return hits, ts

def collapse(con, ranked, k):
    """ranked decision ids -> current decisions, one per near-duplicate cluster, best rank kept."""
    out, keys = [], set()
    for d in ranked:
        cur = chain(con, d)[-1]; key = canon(con, cur)
        if key in keys: continue
        keys.add(key); out.append((d, cur))
        if len(out) >= k: break
    return out

def card(con, did):
    r = con.execute("""SELECT d.decision_id, d.scope, d.status, d.decided_at, d.decision, d.reason, d.quote, d.session_id, d.msg_seq,
                              d.superseded_by, s.title FROM decisions d LEFT JOIN sessions s USING(session_id) WHERE decision_id=?""", (did,)).fetchone()
    keys = ('id', 'scope', 'status', 'decided_at', 'decision', 'reason', 'quote', 'session', 'msg_seq', 'superseded_by', 'session_title')
    return dict(zip(keys, r))

def strip_prefix(ev):
    """the answerer sometimes copies the 'D-1047 [active] 2026-06-05' card prefix into its evidence"""
    return re.sub(r'^\s*(D-\d+\s*)?(\[[a-z_]+\]\s*)?(\d{4}-\d{2}-\d{2}\s*)?', '', ev or '')

def _line(con, did, n=None):
    r = con.execute('SELECT status, decided_at, decision FROM decisions WHERE decision_id=?', (did,)).fetchone()
    t = r[2] if n is None or len(r[2]) <= n else r[2][:n] + '…'
    return f"{did} [{r[0]}] {(r[1] or '')[:10]} {t}"

def _reason(con, did):
    r = con.execute('SELECT reason FROM decisions WHERE decision_id=?', (did,)).fetchone()
    return (r[0] or '').strip() if r else ''

def render_v4(con, cands, reasons=False):
    out = []
    for c in cands:
        out.append(_line(con, c['id']))
        if reasons and _reason(con, c['id']): out.append('   이유: ' + _reason(con, c['id']))
        h = history(con, c['id'])
        if h: out.append('   이력(이전 → 이후): ' + ' → '.join(_line(con, d, 140) for d in h))
        for d in dups(con, c['id']): out.append('   같은 결정: ' + _line(con, d, 140))
    return '\n'.join(out)

def _alts(raw):
    """alternatives column holds free text or a JSON list"""
    raw = (raw or '').strip()
    if not raw or raw in ('[]', 'null'): return []
    try:
        v = json.loads(raw)
        if isinstance(v, list): return [str(x).strip() for x in v if str(x).strip()]
    except (json.JSONDecodeError, TypeError): pass
    return [x.strip() for x in re.split(r'\s*[;,/]\s*(?=[^)]*(?:\(|$))', raw) if x.strip()] if ' vs ' not in raw else [raw]

def _bigrams(t):
    t = re.sub(r'[\s\W_]+', '', (t or '').lower()); return {t[i:i + 2] for i in range(len(t) - 1)} or {t}

def _same_alt(a, b, th=0.45):
    """same rejected alternative written twice (recorded vs backfilled): char-bigram overlap (Korean + English)."""
    A, B = _bigrams(a), _bigrams(b)
    if min(len(A), len(B)) < 0.4 * max(len(A), len(B)): return False     # a single word vs a whole sentence: different
    return len(A & B) / max(1, min(len(A), len(B))) >= 0.65 or len(A & B) / max(1, len(A | B)) >= th

def conflicts(con, did):
    """open competing-decision issues this decision is part of: [{with, topic, issue, since}], one entry per other decision.
    An issue is closed (state != 'open') once a supersede link settles it, so only unresolved conflicts come back."""
    if not _has(con, 'issues'): return []
    out = []
    for iid, target, detail, created in con.execute("""SELECT id, target, detail, created_at FROM issues
                                                       WHERE kind='competing_actives' AND state='open' AND ','||target||',' LIKE ?""", (f'%,{did},%',)):
        topic = (json.loads(detail or '{}') or {}).get('topic')
        others = [o for o in target.split(',') if o and o != did]
        live = {d for (d,) in con.execute(f"SELECT decision_id FROM decisions WHERE status='active' AND decision_id IN ({','.join('?' * len(others))})", others)} if others else set()
        out += [{'with': o, 'topic': topic, 'issue': iid, 'since': created} for o in others if o in live]   # replaced ones drop out
    return out

def why_block(con, did):
    """spec template §4 '왜': <결정> — <이유>. 기각: <대안>
    rejected alternatives come from: recorded (extraction), backfilled (why_backfill table, verbatim-checked against the
    source messages), superseded (earlier decisions this one replaced)."""
    d, reason, alts = con.execute('SELECT decision, reason, alternatives FROM decisions WHERE decision_id=?', (did,)).fetchone()
    reason = (reason or '').strip(); rej = [{'text': a, 'source': 'recorded'} for a in _alts(alts)]
    if _has(con, 'why_backfill'):
        b = con.execute('SELECT reason, alternatives FROM why_backfill WHERE decision_id=? AND verified=1', (did,)).fetchone()
        if b:
            if not reason and b[0]: reason = b[0]; reason_src = 'backfilled'
            for a in json.loads(b[1] or '[]'):
                if not any(_same_alt(a, r['text']) for r in rej): rej.append({'text': a, 'source': 'backfilled'})
    for p in history(con, did):
        rej.append({'text': con.execute('SELECT decision FROM decisions WHERE decision_id=?', (p,)).fetchone()[0], 'source': 'superseded', 'id': p})
    src = 'recorded' if (con.execute('SELECT reason FROM decisions WHERE decision_id=?', (did,)).fetchone()[0] or '').strip() else ('backfilled' if reason else None)
    line = d.rstrip('.') + ' — ' + (reason.rstrip('.') if reason else '(이유 기록 없음)') + '.'
    alt = [r for r in rej if r['source'] != 'superseded']; prev = [r for r in rej if r['source'] == 'superseded']
    if alt: line += ' 기각: ' + ', '.join(r['text'].rstrip('.') for r in alt) + '.'
    if prev: line += ' 이전 결정(나중에 바뀜): ' + ' → '.join(r['text'].rstrip('.') for r in prev) + '.'
    return {'decision': d, 'reason': reason or None, 'reason_source': src, 'rejected': rej,
            'reason_missing': not reason, 'rejected_missing': not rej, 'spec_line': line}

def _evidence_ok(con, did, ev):
    srcs = [norm(con.execute('SELECT decision FROM decisions WHERE decision_id=?', (did,)).fetchone()[0]), norm(_reason(con, did))]
    parts = [norm(p).rstrip('…') for p in re.split(r'\s*이유\s*:\s*', strip_prefix(ev)) if norm(p)]
    return bool(parts) and all(any(p in s_ for s_ in srcs if s_) for p in parts)

def answer(con, q, cands, verify=None, order='rank', partial='demote', verify_model=None):
    """v7 = v6 checks, but the answerer may return several decisions (max 3). Each one is evidence-checked and verified
    separately (V6). Survivors are resolved to their current decision and de-duplicated; the latest one is the primary
    answer, the rest are 'alternatives' -> status 'multiple' (the caller sees every decision that answers instead of one
    arbitrary pick: different projects / periods / sides of the same subject)."""
    res = {'answer': '모름', 'picked': None, 'chain': [], 'duplicates': [], 'alternatives': [], 'status': 'not_found', 'trace': []}
    if not cands: res['trace'].append('no_candidates'); return res
    shown = set(); crank = {}
    for i, c in enumerate(cands):
        fam = {c['id'], *history(con, c['id']), *dups(con, c['id'])}; shown |= fam
        for x in fam: crank.setdefault(x, i)
    out, _ = llm(GROUNDED_V7.format(q=q, cands=render_v4(con, cands, reasons=True)), 'query_answer', keys={'answers': [dict]})
    picks = [x for x in (out.get('answers') or []) if isinstance(x, dict)][:3]
    found = {}
    for x in picks:
        a = str(x.get('id', '')).strip()
        if a not in shown: res['trace'].append(f'no_id {a}'); continue
        if not _evidence_ok(con, a, x.get('evidence')): res['trace'].append(f'evidence_not_in_decision ({a})'); continue
        cur = chain(con, a, pending=True)[-1]; ch = history(con, cur) + [cur]
        key = canon(con, cur)
        if key in found: continue
        rs = _reason(con, a)
        dtext = _line(con, a) + (f'\n   이유: {rs}' if rs else '\n   이유: (기록 없음)')
        htext = ('대체 이력:\n' + '\n'.join(('▶ ' if d == a else '  ') + _line(con, d) for d in ch)) if len(ch) > 1 else ''
        v, _ = llm((verify or VERIFY_V8).format(q=q, d=dtext, hist=htext), 'query_verify', model=verify_model)
        if v.get('answers') is not True: res['trace'].append(f'verifier_rejected {a}'); continue
        if v.get('partial') is True and partial == 'drop': res['trace'].append(f'partial_dropped {a}'); continue
        if v.get('partial') is True and partial == 'demote':      # not an answer; shown separately so the caller still sees it
            res.setdefault('partial_candidates', []).append({'id': cur, 'picked': a, 'asked': v.get('asked'), 'gives': v.get('gives'), 'why': v.get('why')})
            res['trace'].append(f'partial_demoted {a}'); continue
        when = con.execute('SELECT decided_at FROM decisions WHERE decision_id=?', (cur,)).fetchone()[0] or ''
        found[key] = {'answer': cur, 'picked': a, 'chain': ch, 'when': when, 'rank': (crank.get(a, 99), len(found)), 'partial': v.get('partial') is True,
                      'reason_missing': v.get('reason_missing') is True, 'why': v.get('why')}
        res['trace'].append(f'ok {a}' + (f' -> {cur}' if cur != a else '') + (' (partial)' if v.get('partial') is True else ''))
    if not found:
        if res.get('partial_candidates'): res['status'] = 'partial_only'      # v10: nothing answers fully; see partial_candidates
        return res
    if order == 'rank': ranked = sorted(found.values(), key=lambda f: f['rank'])     # v9: best retrieval rank first, answerer order breaks ties
    else: ranked = sorted(found.values(), key=lambda f: f['when'], reverse=True)      # v7/v8: newest first
    top = ranked[0]
    res.update(answer=top['answer'], picked=top['picked'], chain=top['chain'], duplicates=dups(con, top['answer']),
               partial=top['partial'], reason_missing=top['reason_missing'], why=top['why'],
               why_block=why_block(con, top['answer']),
               alternatives=[{**{k: f[k] for k in ('answer', 'picked', 'chain', 'when', 'partial')}, 'why_block': why_block(con, f['answer'])} for f in ranked[1:]],
               status='multiple' if len(ranked) > 1 else ('partial' if top['partial'] else 'found'))
    return res

def candidates_block(con, hits, res=None):
    """top-k retrieval candidates shown to the answerer, with what happened to each.
    hits: [(matched_id, current_id)] in rank order (collapse() output). res: answer() result or None.
    outcome: selected (primary answer) | alternative (extra answer) | partial (v10 partial_candidates) | rejected_by_verifier | evidence_failed | not_selected"""
    tr = ' '.join((res or {}).get('trace', []))
    primary = (res or {}).get('answer'); alts = {x['answer'] for x in (res or {}).get('alternatives', [])}
    out = []
    for i, (m, c) in enumerate(hits, 1):
        st, at, sc, txt = con.execute('SELECT status, decided_at, scope, decision FROM decisions WHERE decision_id=?', (c,)).fetchone()
        fam = {c, m, *history(con, c), *dups(con, c)}          # ids that count as "this candidate"
        if res is None: oc = None
        elif primary in fam or canon(con, primary) == canon(con, c): oc = 'selected'
        elif fam & alts: oc = 'alternative'
        elif any(f'partial_demoted {x}' in tr for x in fam): oc = 'partial'
        elif any(f'verifier_rejected {x}' in tr for x in fam): oc = 'rejected_by_verifier'
        elif any(f'evidence_not_in_decision ({x})' in tr for x in fam): oc = 'evidence_failed'
        else: oc = 'not_selected'
        out.append({'rank': i, 'id': c, 'matched': m, 'status': st, 'decided_at': at, 'scope': sc, 'text': txt,
                    'history': history(con, c), 'duplicates': dups(con, c), **({'outcome': oc} if oc else {})})
    return out

def by_file(con, fname, q=None, window_dist=2, limit=20):
    """decisions linked to a file (basename or path suffix). Ranked: strong links (file named in decision/reason/quote)
    first, then mentions within `window_dist` messages of the decision; inside each tier newest first. Superseded
    decisions are resolved to their current decision. If q is given, BM25 order over the linked set is used inside tiers."""
    if not _has(con, 'decision_files'): raise RuntimeError('run decision_files.py first')
    base = fname.split('/')[-1].lower()
    rows = con.execute("""SELECT df.decision_id, df.file, df.source, df.weight, df.dist, d.decided_at FROM decision_files df
                          JOIN decisions d USING(decision_id) WHERE df.basename=? AND coalesce(d.status,'')<>'abandoned'""", (base,)).fetchall()
    if '/' in fname: rows = [r for r in rows if r[1].lower().endswith(fname.lower().lstrip('./')) or r[1].lower() == base]
    rel = {}
    if q:
        for i, (m, cur, _) in enumerate(retrieve(con, q, None, 200)[0]): rel.setdefault(m, i); rel.setdefault(cur, i)
    best = {}
    for did, f, src, w, dist, at in rows:
        if src == 'window' and dist > window_dist: continue
        cur = resolve(con, did)
        tier = 0 if src in ('decision', 'quote', 'edit_after', 'edit_episode') else 1
        key = (tier, rel.get(did, rel.get(cur, 999)) if q else 0, -(int((at or '0000')[:10].replace('-', '')) if at else 0))
        if cur not in best or key < best[cur][0]: best[cur] = (key, did, src, dist)
    out = []
    for cur, (key, did, src, dist) in sorted(best.items(), key=lambda x: x[1][0])[:limit]:
        st, at, txt = con.execute('SELECT status, decided_at, decision FROM decisions WHERE decision_id=?', (cur,)).fetchone()
        out.append({'id': cur, 'matched': did, 'link': src, 'dist': dist, 'status': st, 'decided_at': at, 'text': txt,
                    'history': history(con, cur)})
    return out

def retrieve_scoped(con, ranked, q, scope, k=5):
    """keep only decisions of the caller's project; refill from scoped BM25 if fewer than k survive."""
    sc = lambda d: con.execute('SELECT scope FROM decisions WHERE decision_id=?', (d,)).fetchone()[0]
    keep = [d for d in ranked if sc(d) == scope]
    if len(collapse(con, keep, k)) < k:
        keep += [m for m, _, _ in retrieve(con, q, scope, k * 3)[0] if m not in keep]
    return keep

def ask(con, q, purpose=None, scope=None, k=5, idx=None):
    """full lookup: BM25 (+ dense hybrid with rerank when idx is given) -> scope filter -> chains/duplicates collapsed ->
    top-k cards -> answer(). Returns (result, hits, query text). idx: dense.Index over 'decision | quote' texts."""
    qq = q.strip() + (f' (작업: {purpose.strip()})' if purpose and purpose.strip() else '')
    bm = [cur for _, cur, _ in retrieve(con, qq, None, 30)[0]]
    if idx is not None:
        from . import dense
        ranked = dense.hybrid_decisions(idx, con, qq, bm, 10) or bm
    else: ranked = bm
    if scope: ranked = retrieve_scoped(con, ranked, qq, scope, k)
    hits = collapse(con, ranked, k)
    res = answer(con, qq, [card(con, cur) for _, cur in hits])
    return res, hits, qq
