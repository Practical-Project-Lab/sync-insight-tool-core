"""Local dense retrieval for the v1 server: bge-m3 embeddings + bge-reranker-v2-m3, on cuda / mps / cpu.

Same pipeline as gpu_index.py `query` (which needs the GPU server over ssh), run in-process instead:
  decisions : hybrid_rerank = RRF(k=60) over BM25 top-30 + dense top-30, cross-encoder rerank -> top-10
  episodes  : dense top-N over L1 (request + summary); the server fuses it with its BM25 list by RRF
              (bge-m3 is multilingual, so a Korean question reaches English requests that BM25 cannot)

Embeddings are cached next to the database (<db>.dense.pt). Each entry is keyed by id and a hash of its text, so new or
changed rows are encoded on the next load and the rest is reused.
Needs torch + sentence-transformers (pip install "agentmem[dense]"). Model paths: env BGE_M3 / BGE_RERANKER, else
<models_dir>/bge-m3 and <models_dir>/bge-reranker-v2-m3 (agentmem.toml [dense]), else the Hugging Face ids.
"""
import hashlib, os, threading, time

MODELS_DIR = 'models'          # set by config.setup_dense
_lock = threading.Lock()
_M = {}

def available():
    try:
        import torch, sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False

def _path(env, local, hub):
    if os.environ.get(env): return os.environ[env]
    p = os.path.join(MODELS_DIR, local)
    return p if os.path.isdir(p) else hub

def _dev():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

def encoder():
    if 'enc' not in _M:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(_path('BGE_M3', 'bge-m3', 'BAAI/bge-m3'), device=_dev()); m.max_seq_length = 512
        if _dev() == 'cuda': m.half()
        _M['enc'] = m
    return _M['enc']

def reranker():
    if 'rr' not in _M:
        from sentence_transformers import CrossEncoder
        r = CrossEncoder(_path('BGE_RERANKER', 'bge-reranker-v2-m3', 'BAAI/bge-reranker-v2-m3'), device=_dev(), max_length=512)
        if _dev() == 'cuda': r.model.half()
        _M['rr'] = r
    return _M['rr']

def rrf(lists, k=60, top=30):
    s = {}
    for l in lists:
        for r, d in enumerate(l, 1): s[d] = s.get(d, 0) + 1 / (k + r)
    return [d for d, _ in sorted(s.items(), key=lambda x: -x[1])][:top]

def _h(t): return hashlib.sha1(t.encode()).hexdigest()[:16]

class Index:
    """ids + normalized embeddings for one table; `rows` = [(id, text)]."""
    def __init__(self, cache, name):
        self.cache, self.name = cache, name; self.ids, self.text, self.emb = [], {}, None

    def sync(self, rows, log=print):
        import torch
        with _lock:
            old = {}
            if os.path.exists(self.cache):
                c = torch.load(self.cache).get(self.name)
                if c: old = {i: (h, e) for i, h, e in zip(c['ids'], c['hash'], c['emb'])}
            ids = [i for i, _ in rows]; hashes = [_h(t) for _, t in rows]
            todo = [k for k, (i, h) in enumerate(zip(ids, hashes)) if old.get(i, (None,))[0] != h]
            if todo:
                t0 = time.time()
                E = encoder().encode([rows[k][1] for k in todo], batch_size=32, normalize_embeddings=True, convert_to_tensor=True,
                                     show_progress_bar=False).float().cpu()
                new = dict(zip(todo, E))
                log(f'[dense] {self.name}: encoded {len(todo)}/{len(ids)} in {time.time() - t0:.0f}s')
            else: new = {}
            emb = torch.stack([new[k] if k in new else old[ids[k]][1] for k in range(len(ids))]) if ids else torch.zeros(0, 1024)
            self.ids, self.text, self.emb = ids, dict(rows), emb
            if todo or len(old) != len(ids):
                allc = torch.load(self.cache) if os.path.exists(self.cache) else {}
                allc[self.name] = {'ids': ids, 'hash': hashes, 'emb': emb.half()}
                tmp = self.cache + '.tmp'; torch.save(allc, tmp); os.replace(tmp, self.cache)
        return self

    def top(self, q, k=30, among=None):
        """dense top-k ids for question q; among = optional set of allowed ids."""
        import torch
        if not self.ids: return []
        with _lock:
            Q = encoder().encode([q], normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False).float().cpu()
        s = (Q @ self.emb.float().T)[0]
        if among is not None:
            mask = torch.tensor([i in among for i in self.ids]); s = torch.where(mask, s, torch.full_like(s, -2.0))
        idx = torch.topk(s, k=min(k, len(self.ids))).indices.tolist()
        return [(self.ids[i], float(s[i])) for i in idx if s[i] > -2.0]

    def rerank(self, q, ids, k=10):
        if not ids: return []
        with _lock:
            sc = reranker().predict([(q, self.text[d]) for d in ids], batch_size=32, show_progress_bar=False)
        return [d for d, _ in sorted(zip(ids, sc), key=lambda x: -float(x[1]))][:k]

# ---------------------------------------------------------------- the two tables the server uses
def decision_rows(dcon):
    """same text as dedup.export / the evaluation bundles: 'decision | quote'"""
    return [(d, f'{t} | {q or ""}') for d, t, q in dcon.execute("SELECT decision_id, decision, quote FROM decisions WHERE coalesce(status,'')<>'abandoned'")]

def episode_rows(con):
    return [(e, f'{(r or "")[:1500]}\n{s or ""}'.strip()) for e, r, s in con.execute('SELECT episode_id, request, summary FROM episodes')]

def hybrid_decisions(idx, dcon, q, bm25_ids, k=10):
    """bm25_ids: query.retrieve(...) top-30 current ids. Returns reranked top-k decision ids (gpu_index.query order)."""
    dense = [d for d, _ in idx.top(q, 30)]
    return idx.rerank(q, rrf([bm25_ids, dense]), k)
