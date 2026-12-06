"""Near-duplicate merging (soft merge; nothing is deleted). Needs dense (bge-m3 + reranker).

1. candidates: active/active pairs of the same scope, top-5 neighbours with cosine >= 0.70 on the decision sentence alone
   (quotes are session-specific and drown the similarity of restated decisions), plus a cross-encoder score (both
   directions averaged). Pairs judged in an earlier run are not judged again (table dedup_judged).
2. the LLM names each side's target, then A=>B and B=>A. same = mutual entailment of the core conclusion;
   one_way with cross-encoder >= CE_MERGE is merged too; other one_way pairs become 'related' links (shown, not merged).
3. union-find over merged pairs -> dup_of(decision_id, canonical_id); canonical = latest decision of the cluster.
   Retrieval shows one member per cluster and scoring treats a cluster as one answer.
"""
import collections
from ..llm import llm

TAU, KNN, CE_MERGE = 0.70, 5, 0.95
JUDGE = """각 쌍(A, B)에 대해 판정하라. 같은 프로젝트 개발 세션에서 뽑은 결정들이다.
1. target_a / target_b: 각 결정이 적용되는 대상(파일·모듈·컴포넌트·버전·작업 종류)을 짧게 적는다.
2. a_implies_b: A만 알아도 B의 핵심 결론(무엇을 어떻게 한다)을 알 수 있는가. 이유·표현·사소한 세부 차이는 무시.
3. b_implies_a: 그 반대.
대상이 다르면 두 함의 모두 false다(예: Examples.Web 설정 vs Demos.Web 설정).
JSON만 출력: {{"items":[{{"pair":1,"target_a":"..","target_b":"..","a_implies_b":true,"b_implies_a":false}}]}}

{pairs}
"""

def candidates(con, D, cache):
    import torch
    rows = con.execute("SELECT decision_id, decision, scope FROM decisions WHERE status='active'").fetchall()
    idx = D.Index(cache, 'decision_sentences').sync([(d, t or '') for d, t, _ in rows])
    pos = {d: i for i, d in enumerate(idx.ids)}; scope = {d: s for d, _, s in rows}
    E = idx.emb.float(); ids = [d for d, _, _ in rows]
    I = torch.tensor([pos[d] for d in ids]); S = E[I] @ E[I].T
    pairs, seen = [], set()
    for a in range(len(ids)):
        same = torch.tensor([scope[ids[b]] == scope[ids[a]] and b != a for b in range(len(ids))])
        s = torch.where(same, S[a], torch.full_like(S[a], -1.0))
        for c, b in zip(*torch.topk(s, k=min(KNN, len(ids))) if len(ids) > 1 else ([], [])):
            c, b = float(c), int(b); key = tuple(sorted((ids[a], ids[b])))
            if c >= TAU and key not in seen: seen.add(key); pairs.append((key[0], key[1], round(c, 4)))
    return pairs, idx

def judge(pairs, text, batch=12):
    out = {}
    for i in range(0, len(pairs), batch):
        part = pairs[i:i + batch]
        res, _ = llm(JUDGE.format(pairs='\n'.join(f'{j}. A={a}: "{text[a]}"\n   B={b}: "{text[b]}"' for j, (a, b, *_) in enumerate(part, 1))), 'dedup_judge', keys={'items': [dict]})
        lab = {it.get('pair'): ('same' if it.get('a_implies_b') is True and it.get('b_implies_a') is True
                                else 'one_way' if (it.get('a_implies_b') is True or it.get('b_implies_a') is True) else 'different')
               for it in res.get('items', []) if isinstance(it, dict)}
        for j, (a, b, *_) in enumerate(part, 1): out[(a, b)] = lab.get(j, 'missing')
    return out

def run(con, D, cache):
    if D is None: return {'skipped': 'dense retrieval not available (pip install "agentmem[dense]")'}
    pairs, idx = candidates(con, D, cache)
    done = {(a, b) for a, b in con.execute("SELECT a, b FROM dedup_judged WHERE label != 'missing'")}
    new = [p for p in pairs if (p[0], p[1]) not in done]
    text = dict(con.execute('SELECT decision_id, decision FROM decisions'))
    if new:
        rr = D.reranker()
        s1 = rr.predict([(text[a], text[b]) for a, b, _ in new], batch_size=32, show_progress_bar=False)
        s2 = rr.predict([(text[b], text[a]) for a, b, _ in new], batch_size=32, show_progress_bar=False)
        lab = judge(new, text)
        con.executemany('INSERT OR REPLACE INTO dedup_judged VALUES (?,?,?,?,?)',
                        [(a, b, c, round((float(x) + float(y)) / 2, 4), lab[(a, b)]) for (a, b, c), x, y in zip(new, s1, s2)])
    allj = con.execute('SELECT a, b, ce, label FROM dedup_judged').fetchall()
    same = [(a, b) for a, b, ce, l in allj if l == 'same' or (l == 'one_way' and ce >= CE_MERGE)]
    related = [(a, b) for a, b, ce, l in allj if l == 'one_way' and ce < CE_MERGE]
    con.execute("DELETE FROM links WHERE kind IN ('duplicate','related') AND created_by='dedup'")
    con.executemany("INSERT INTO links VALUES ('decision',?, 'decision',?, 'duplicate','dedup','confirmed',NULL)", same)
    con.executemany("INSERT INTO links VALUES ('decision',?, 'decision',?, 'related','dedup','pending','one_way_entailment')", related)
    par = {}
    def f(x):
        par.setdefault(x, x)
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in same: par[f(a)] = f(b)
    groups = collections.defaultdict(list)
    for x in list(par): groups[f(x)].append(x)
    when = dict(con.execute('SELECT decision_id, decided_at FROM decisions'))
    con.execute('DELETE FROM dup_of')
    cl = [sorted(g, key=lambda d: (when.get(d) or '', d)) for g in groups.values() if len(g) > 1]
    for g in cl: con.executemany('INSERT INTO dup_of VALUES (?,?)', [(d, g[-1]) for d in g])
    con.commit()
    return {'candidate_pairs': len(pairs), 'judged_now': len(new), 'merged_pairs': len(same), 'related_pairs': len(related),
            'clusters': len(cl), 'members': sum(map(len, cl))}
