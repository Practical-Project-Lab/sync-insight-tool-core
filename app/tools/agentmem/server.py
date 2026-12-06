"""REST server: episode search and decision answers over the two stores (standard library + optional dense).

started by `agentmem serve` (see cli.py). Endpoints: POST /v1/search, POST /v1/answer, GET /v1/episodes,
GET /v1/episodes/{id}, GET /v1/sessions/{id}, POST /v1/classify, POST /v1/document_pack, GET /v1/categories (spec: openapi.yaml, docs/API.md),
POST /mcp (MCP tools, agentmem/mcp.py, docs/MCP.md).
Binds to 127.0.0.1 by default: episodes contain raw transcript content (tool inputs and outputs).

One server serves every project store (layout per_project: <data>/<project>/). A request picks its store with `scope`
(search: filters.repo_id too; episodes / sessions by id: the store that holds the session). With one store the scope is
only a filter, as before; with several, a request without scope gets 400 listing the projects.
CFG['db' | 'ddb' | 'ep_idx' | 'dec_idx'] resolve to the store picked for the current request (thread-local).
"""
import json, os, re, sqlite3, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote

from . import episode_store as S
from .episodes import CATEGORIES

API_VERSION = '1.2'
STORES = {}                      # project name ('' for layout single) -> {db, ddb, ep_idx, dec_idx}
_cur = threading.local()

class _Cfg(dict):
    PER_STORE = ('db', 'ddb', 'ep_idx', 'dec_idx')
    def __getitem__(self, k):
        if k in self.PER_STORE: return current()[k]
        return dict.__getitem__(self, k)

CFG = _Cfg({'cfg': None, 'llm': True, 'log': None})

def select(name=None):
    """pick the store for this request"""
    if name and name in STORES: _cur.name = name; return name
    if len(STORES) == 1: _cur.name = next(iter(STORES)); return _cur.name      # one store: scope stays a filter
    if not STORES: raise ApiError(503, 'INDEX_UNAVAILABLE', 'no project store yet: run agentmem update')
    if name: raise bad(f'unknown scope {name!r}; projects: {sorted(STORES)}')
    raise bad(f'scope is required when the server holds several projects: one of {sorted(STORES)}')

def current():
    name = getattr(_cur, 'name', None)
    if name not in STORES: select(None); name = _cur.name
    return STORES[name]

_where = {}
def locate(session_id):
    """pick the store that holds this session (episode / session lookups by id)"""
    if len(STORES) <= 1 or not session_id: return select(None)
    if session_id not in _where:
        for name, st in STORES.items():
            con = sqlite3.connect(st['db'])
            try: hit = con.execute('SELECT 1 FROM sessions WHERE session_id=?', (session_id,)).fetchone()
            finally: con.close()
            if hit: _where[session_id] = name; break
    if session_id not in _where: raise ApiError(404, 'NOT_FOUND', f'session {session_id} not found in any project')
    return select(_where[session_id])
DENSE_K = 50                     # dense candidates per search, fused with the BM25 list by RRF
_log_lock = threading.Lock()

def log_query(rec):
    if not CFG['log']: return
    rec = {'ts': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **rec}
    os.makedirs(os.path.dirname(CFG['log']) or '.', exist_ok=True)
    with _log_lock, open(CFG['log'], 'a') as f: f.write(json.dumps(rec, ensure_ascii=False) + '\n')
DETAIL = {'L1', 'L2', 'L3'}

class ApiError(Exception):
    def __init__(self, status, code, msg, retryable=False):
        super().__init__(msg); self.status, self.code, self.msg, self.retryable = status, code, msg, retryable

def bad(msg): return ApiError(400, 'INVALID_ARGUMENT', msg)

def cons():
    con = sqlite3.connect(CFG['db'], timeout=30)
    dcon = sqlite3.connect(CFG['ddb'], timeout=30) if CFG['ddb'] else None
    return con, dcon

# ---------------------------------------------------------------- filters shared by search and list
def where(f, as_of=None):
    w, p = [], []
    if f.get('project_path'): w.append("e.project_path LIKE ? ESCAPE '\\'"); p.append(re.sub(r'([%_\\])', r'\\\1', f['project_path']) + '%')
    if f.get('repo_id'): w.append('e.repo_id = ?'); p.append(f['repo_id'])
    if f.get('time_from'): w.append('e.t_start >= ?'); p.append(f['time_from'])
    if f.get('time_to'): w.append('e.t_start < ?'); p.append(f['time_to'])
    if as_of: w.append('e.ingested_at < ?'); p.append(as_of)
    for key, col in (('agents', 'e.agent'), ('episode_ids', 'e.episode_id')):
        if f.get(key): w.append(f"{col} IN ({','.join('?' * len(f[key]))})"); p += f[key]
    if f.get('exclude_ids'): w.append(f"e.episode_id NOT IN ({','.join('?' * len(f['exclude_ids']))})"); p += f['exclude_ids']
    if f.get('files'):
        w.append('(' + ' OR '.join(['EXISTS (SELECT 1 FROM modifications m WHERE m.episode_id=e.episode_id AND m.file LIKE ?)'] * len(f['files'])) + ')')
        p += ['%' + x for x in f['files']]
    if f.get('tools'):
        w.append(f"EXISTS (SELECT 1 FROM tool_calls t WHERE t.episode_id=e.episode_id AND t.tool IN ({','.join('?' * len(f['tools']))}))"); p += f['tools']
    return w, p

def fts_query(text):
    """trigram FTS5: OR of quoted terms >= 3 chars. 2-char terms (most Korean words: 충돌, 판정) cannot match a trigram
    index, so they are returned separately and matched with instr() over the same fields."""
    terms = list(dict.fromkeys(re.findall(r'[\w.\-/]+', text.lower())))
    long_ = [t for t in terms if len(t) >= 3]; short = [t for t in terms if len(t) == 2]
    return ' OR '.join('"' + t.replace('"', '""') + '"' for t in long_), long_, short

SHORT_W = (1.0, 0.5, 1.5, 2.0, 0.5)   # request, final_reply, summary, files, tools (same weights as bm25 columns)
def short_score(row, short):
    return sum(w for t in short for w, v in zip(SHORT_W, row[1:6]) if v and t in v.lower())

def matched_on(row, terms):
    fields = (('L1.request', 1), ('L1.final_reply', 2), ('L1.summary', 3), ('modifications.file', 4), ('L3.tool', 5))
    low = [t.lower() for t in terms]
    return [name for name, i in fields if row[i] and any(t in row[i].lower() for t in low)]

def index_info(con, dense=False):
    n, upto = con.execute('SELECT count(*), max(ingested_at) FROM episodes').fetchone()
    r = 'bm25 (sqlite fts5 trigram) + 2-char term match'
    return {'episodes': n, 'ingested_upto': upto, 'retriever': r + (' + dense bge-m3 (RRF)' if dense else '')}

def rrf_scores(lists, k=60):
    s = {}
    for l in lists:
        for r, d in enumerate(l, 1): s[d] = s.get(d, 0) + 1 / (k + r)
    return s

def detail_of(v, default=('L1',)):
    if v is None: return list(default)
    v = v if isinstance(v, list) else [x for x in v.split(',') if x]
    if any(x not in DETAIL for x in v): raise bad(f'detail must be among {sorted(DETAIL)}')
    return v

def int_of(v, name, lo, hi=None, default=None):
    if v is None: return default
    try: v = int(v)
    except (TypeError, ValueError): raise bad(f'{name} must be an integer')
    if v < lo or (hi is not None and v > hi): raise bad(f'{name} out of range')
    return v

# ---------------------------------------------------------------- handlers
def classify(text):
    if not CFG['llm']: raise ApiError(503, 'CLASSIFIER_FAILED', 'classifier disabled (llm off); pass category or category_mode=ignore', False)
    from . import classify as C
    from .llm import BudgetExceeded
    try: cat, cost = C.classify(text)
    except BudgetExceeded as e: raise ApiError(429, 'BUDGET_EXCEEDED', str(e))
    except Exception as e: raise ApiError(503, 'CLASSIFIER_FAILED', f'classifier error: {e}', True)
    if not cat['code']: raise ApiError(503, 'CLASSIFIER_FAILED', 'classifier returned no valid category', True)
    return cat, cost

def search(body):
    t0 = time.time()
    if not isinstance(body, dict) or not isinstance(body.get('query'), str) or not body['query'].strip(): raise bad('query (non-empty string) is required')
    mode = body.get('category_mode', 'boost')
    if mode not in ('filter', 'boost', 'ignore'): raise bad('category_mode must be filter | boost | ignore')
    cat_in = body.get('category')
    if cat_in is not None and cat_in not in CATEGORIES: raise bad(f'category must be one of {list(CATEGORIES)}')
    detail = detail_of(body.get('detail'))
    l3_limit = int_of(body.get('l3_limit'), 'l3_limit', 0, 200, 20)
    limit = int_of(body.get('limit'), 'limit', 1, 50, 5)
    f = body.get('filters') or {}
    if not isinstance(f, dict): raise bad('filters must be an object')
    select(body.get('scope') or f.get('repo_id'))
    for k in ('episode_ids', 'exclude_ids'):
        if len(f.get(k) or []) > 1000: raise bad(f'{k}: at most 1000 ids')
    try: offset = S.dec_cursor(body.get('cursor'))
    except ValueError: raise bad('bad cursor')
    retr = body.get('retriever', 'hybrid')
    if retr not in ('hybrid', 'bm25'): raise bad('retriever must be hybrid | bm25')
    use_dense = retr == 'hybrid' and CFG['ep_idx'] is not None
    cost = 0.0; warnings = []
    if cat_in: cat = {'code': cat_in, 'label': CATEGORIES[cat_in], 'source': 'user', 'confidence': None, 'alternatives': []}
    elif mode == 'ignore': cat = None
    elif not CFG['llm']:
        if mode == 'filter': raise ApiError(503, 'CLASSIFIER_FAILED', 'classifier disabled (--no-llm); pass category')
        cat = None; mode = 'ignore'; warnings.append({'code': 'CLASSIFIER_FAILED', 'message': 'classifier disabled (--no-llm); searched without category'})
    else:
        try: cat, cost = classify(body['query'])
        except ApiError as e:
            if e.code != 'CLASSIFIER_FAILED' or mode == 'filter': raise
            cat = None; mode = 'ignore'; warnings.append({'code': e.code, 'message': e.msg + ' (searched without category)'})
    con, dcon = cons()
    try:
        m, terms, short = fts_query(body['query'])
        w, p = where(f, body.get('as_of'))
        if cat and mode == 'filter': w.append('e.category = ?'); p.append(cat['code'])
        cond = (' AND ' + ' AND '.join(w)) if w else ''
        cols = 'e.episode_id, e.request, e.final_reply, e.summary, e.files, e.tools, e.category'
        rows = {}
        if m:
            for r in con.execute(f'SELECT {cols}, -bm25(episodes_fts, 0, 1.0, 0.5, 1.5, 2.0, 0.5) '
                                 f'FROM episodes_fts JOIN episodes e USING (episode_id) WHERE episodes_fts MATCH ?{cond}', [m] + p):
                rows[r[0]] = r
        if short:
            hit = ' OR '.join(f"instr(lower(coalesce({c},'')), ?) > 0" for c in ('e.request', 'e.final_reply', 'e.summary', 'e.files', 'e.tools'))
            for r in con.execute(f'SELECT {cols}, 0.0 FROM episodes e WHERE ({" OR ".join([f"({hit})"] * len(short))}){cond}',
                                 [t for t in short for _ in range(5)] + p):
                rows.setdefault(r[0], r)
        lexical = bool(m or short)
        if not lexical:                                         # no usable term: newest first inside the filters
            rows = {r[0]: r for r in con.execute(f'SELECT {cols}, 0.0 FROM episodes e WHERE 1=1{cond} ORDER BY e.t_start DESC LIMIT 1000', p)}
        dense_ids = []
        if use_dense:                                           # dense top-K inside the same filters
            among = {r[0] for r in con.execute(f'SELECT e.episode_id FROM episodes e WHERE 1=1{cond}', p)} if cond else None
            dense_ids = [i for i, _ in CFG['ep_idx'].top(body['query'], DENSE_K, among)]
            if dense_ids:
                for r in con.execute(f'SELECT {cols}, 0.0 FROM episodes e WHERE e.episode_id IN ({",".join("?" * len(dense_ids))})', dense_ids):
                    rows.setdefault(r[0], r)
        rows = list(rows.values()); terms = terms + short
        def boost(r, s):
            if cat and mode == 'boost':
                if r[6] == cat['code']: s *= 1.5
                elif r[6] in (cat.get('alternatives') or []): s *= 1.2
            return s
        lex = lambda r: r[7] + short_score(r, short)
        if dense_ids:                                           # RRF over the lexical order and the dense order
            lex_order = [r[0] for r in sorted(rows, key=lambda r: (-lex(r), r[0])) if r[0] not in dense_ids or lex(r) > 0] if lexical else []
            fused = rrf_scores([lex_order, dense_ids] if lex_order else [dense_ids])
            score = lambda r: boost(r, fused.get(r[0], 0.0) * 100)
        else:
            score = lambda r: boost(r, lex(r))
        in_dense = set(dense_ids)
        ranked = sorted(rows, key=lambda r: (-score(r), r[0]))
        page = ranked[offset:offset + limit]
        results = []
        for i, r in enumerate(page):
            ep = S.episode(con, r[0], detail, 0, l3_limit, dcon)
            results.append({'rank': offset + i + 1, 'score': round(score(r), 4),
                            'matched_on': matched_on(r, terms) + (['dense'] if r[0] in in_dense else []), 'episode': ep})
        nxt = S.enc_cursor(offset + limit) if offset + limit < len(ranked) else None
        out = {'api_version': API_VERSION, 'request_id': uuid.uuid4().hex, 'query': {'text': body['query'], 'category': cat},
               'results': results, 'next_cursor': nxt, 'index': index_info(con, bool(use_dense)),
               'usage': {'latency_ms': int(1000 * (time.time() - t0)), 'llm_cost_usd': round(cost, 6)}, 'warnings': warnings}
        log_query({'request_id': out['request_id'], 'endpoint': 'search', 'caller': body.get('caller'), 'query': body['query'],
                   'filters': f or None, 'category': cat and cat['code'], 'category_mode': mode, 'offset': offset,
                   'results': [h['episode']['episode_id'] for h in results], 'latency_ms': out['usage']['latency_ms']})
        return 200, out
    finally:
        con.close(); dcon and dcon.close()

def episode_of(con, sid, at):
    """the episode of session sid that contains time `at` (else the last one that started before it)"""
    if not sid or not at: return None
    r = con.execute('SELECT episode_id FROM episodes WHERE session_id=? AND t_start<=? ORDER BY t_start DESC LIMIT 1', (sid, at)).fetchone()
    return r[0] if r else None

def decision_obj(con, dcon, Q, did, chain=None):
    c = Q.card(dcon, did); w = Q.why_block(dcon, did)
    ch = chain or (Q.history(dcon, did) + [did])
    return {'id': did, 'text': c['decision'], 'scope': c['scope'], 'status': c['status'], 'decided_at': c['decided_at'],
            'why': {'reason': w['reason'], 'reason_source': w['reason_source'], 'rejected': w['rejected'], 'spec_line': w['spec_line']},
            'chain': [{'id': d, 'decided_at': Q.card(dcon, d)['decided_at'], 'text': Q.card(dcon, d)['decision']} for d in ch],
            'evidence': {'session_id': c['session'], 'msg_seq': c['msg_seq'], 'quote': c['quote'],
                         'episode_id': episode_of(con, c['session'], c['decided_at'])},
            'conflicts': Q.conflicts(dcon, did)}

def answer(body):
    """v0.6 decision store, answer v10: hybrid retrieval (BM25 + dense + rerank) -> answerer -> evidence check -> verifier.
    Partial matches are not answers: they come back in partial_candidates (status partial_only when nothing else)."""
    t0 = time.time()
    if not isinstance(body, dict) or not isinstance(body.get('query'), str) or not body['query'].strip(): raise bad('query (non-empty string) is required')
    if not CFG['llm']: raise ApiError(503, 'INDEX_UNAVAILABLE', 'answering needs the LLM (server started with --no-llm); use /v1/search')
    purpose = body.get('purpose'); scope = body.get('scope'); repo = body.get('repo_id')
    for k, v in (('purpose', purpose), ('scope', scope), ('repo_id', repo)):
        if v is not None and not isinstance(v, str): raise bad(f'{k} must be a string')
    if repo and not scope: scope = repo if repo in STORES else repo.rstrip('/').split('/')[-1]     # decision scope = project name
    select(scope)
    if not CFG['ddb']: raise ApiError(503, 'INDEX_UNAVAILABLE', 'no decision store yet: run agentmem update')
    k = int_of(body.get('k'), 'k', 1, 10, 5)
    from . import answer as Q
    from .llm import BudgetExceeded, SPENT
    con, dcon = cons()
    try:
        if scope and not dcon.execute('SELECT 1 FROM decisions WHERE scope=? LIMIT 1', (scope,)).fetchone(): raise bad(f'unknown scope {scope!r}')
        spent0 = SPENT[0]
        try: res, hits, q = Q.ask(dcon, body['query'], purpose, scope, k, CFG['dec_idx'])
        except BudgetExceeded as e: raise ApiError(429, 'BUDGET_EXCEEDED', str(e))
        except Exception as e: raise ApiError(503, 'INTERNAL', f'answering failed: {e}', True)
        ans = None if res['answer'] == '모름' else decision_obj(con, dcon, Q, res['answer'], res['chain'])
        out = {'api_version': API_VERSION, 'request_id': uuid.uuid4().hex,
               'query': {'text': body['query'], 'purpose': purpose, 'scope': scope},
               'status': res['status'], 'answer': ans,
               'alternatives': [decision_obj(con, dcon, Q, x['answer'], x['chain']) for x in res.get('alternatives', [])],
               'partial_candidates': [dict(decision_obj(con, dcon, Q, x['id']), asked=x.get('asked'), gives=x.get('gives'), note=x.get('why'))
                                      for x in res.get('partial_candidates', [])],
               'candidates': [{kk: c[kk] for kk in ('rank', 'id', 'status', 'decided_at', 'scope', 'text', 'outcome') if kk in c}
                              for c in Q.candidates_block(dcon, hits, res)],
               'trace': res['trace'],
               'retriever': 'hybrid_rerank (bm25 + bge-m3 + bge-reranker-v2-m3)' if CFG['dec_idx'] else 'bm25',
               'usage': {'latency_ms': int(1000 * (time.time() - t0)), 'llm_cost_usd': round(SPENT[0] - spent0, 6)}}
        want = body.get('want') or {}
        if not isinstance(want, dict): raise bad('want must be an object')
        if want.get('template') not in (None, 'doc_t3'): raise bad('want.template must be "doc_t3"')
        if want.get('template') == 'doc_t3':             # handoff document material for the answered work (docs/DOCUMENT.md)
            ep = ans and (ans.get('evidence') or {}).get('episode_id')
            out['document_pack'] = document_pack({'feature': want.get('feature') or body['query'], 'purpose': purpose, 'scope': scope,
                                                  'files': want.get('files'), 'episode_ids': [ep] if ep else None,
                                                  'max_items': want.get('max_items'), 'caller': body.get('caller')})[1]
        log_query({'request_id': out['request_id'], 'endpoint': 'answer', 'caller': body.get('caller'), 'query': body['query'],
                   'purpose': purpose, 'scope': scope, 'status': out['status'], 'answer': ans and ans['id'],
                   'alternatives': [x['id'] for x in out['alternatives']], 'partial_candidates': [x['id'] for x in out['partial_candidates']],
                   'candidates': [c['id'] for c in out['candidates']], 'trace': res['trace'], 'latency_ms': out['usage']['latency_ms']})
        return 200, out
    finally:
        con.close(); dcon and dcon.close()

def document_pack(body):
    """T3 handoff-document material (agentmem/docpack.py). Episodes: episode_ids, else the top max_items search hits for
    the feature (inside scope / files). generate=true also writes the document with the team's T3 prompt (needs the LLM)."""
    from . import docpack as DP
    from .llm import BudgetExceeded, SPENT
    t0 = time.time()
    if not isinstance(body, dict) or not isinstance(body.get('feature'), str) or not body['feature'].strip(): raise bad('feature (non-empty string) is required')
    purpose = body.get('purpose') or ''; scope = body.get('scope'); files = body.get('files') or []; ids = body.get('episode_ids')
    if not isinstance(files, list) or not all(isinstance(x, str) for x in files): raise bad('files must be a list of strings')
    if ids is not None and (not isinstance(ids, list) or not all(isinstance(x, str) for x in ids) or not 1 <= len(ids) <= 10): raise bad('episode_ids: 1..10 strings')
    n = int_of(body.get('max_items'), 'max_items', 1, 5, 2)
    cond = body.get('cond', 'IR')
    if cond not in ('IR', 'I0'): raise bad('cond must be IR | I0')
    if scope or not ids: select(scope)
    else: locate(ids[0].rsplit('#', 1)[0])
    if (CFG['ddb'] or body.get('generate')) and not CFG['llm']:
        raise ApiError(503, 'INDEX_UNAVAILABLE', 'the document pack sorts decisions into sections with the LLM (server started with --no-llm)')
    if ids is None:
        f = {k: v for k, v in (('repo_id', scope), ('files', files)) if v}
        ids = [h['episode']['episode_id'] for h in search({'query': body['feature'], 'scope': scope, 'category_mode': 'ignore', 'limit': n, 'filters': f,
                                                            'detail': ['L1'], 'caller': body.get('caller')})[1]['results']]
        if not ids: raise ApiError(404, 'NOT_FOUND', 'no episode matches this feature (try episode_ids, scope or files)')
    con, dcon = cons()
    try:
        eps = [S.episode(con, i, ('L1', 'L2')) for i in ids]
        if None in eps: raise ApiError(404, 'NOT_FOUND', f'episode {ids[eps.index(None)]} not found')
        spent0 = SPENT[0]
        try:
            pack = DP.build(dcon, eps, body['feature'], purpose, files, scope)
            out = {'api_version': API_VERSION, 'request_id': uuid.uuid4().hex, 'pack': pack}
            if body.get('render'): out['prompt_block'] = DP.render(pack)
            if body.get('generate'):
                if body.get('source') is not None:      # memory keeps to conversation records: no outside files as SOURCE
                    raise bad('source is not accepted: the document is written from the recorded diffs')
                out['document'], _ = DP.generate(pack, DP.source_block(eps, pack['project_root']), cond)
                out['source_used'] = 'recorded_diffs'
        except BudgetExceeded as e: raise ApiError(429, 'BUDGET_EXCEEDED', str(e))
        out['usage'] = {'latency_ms': int(1000 * (time.time() - t0)), 'llm_cost_usd': round(SPENT[0] - spent0, 6)}
        log_query({'request_id': out['request_id'], 'endpoint': 'document_pack', 'caller': body.get('caller'), 'query': body['feature'],
                   'purpose': purpose, 'scope': scope, 'episodes': ids, 'generate': bool(body.get('generate')), 'latency_ms': out['usage']['latency_ms']})
        return 200, out
    finally:
        con.close(); dcon and dcon.close()

def list_episodes(q):
    g = lambda k: q.get(k, [None])[0]
    f = {k: g(k) for k in ('project_path', 'repo_id', 'time_from', 'time_to')}
    if g('agent'): f['agents'] = [g('agent')]
    select(g('scope') or g('repo_id'))
    detail = detail_of(g('detail'))
    l3_limit = int_of(g('l3_limit'), 'l3_limit', 1)
    limit = int_of(g('limit'), 'limit', 1, 500, 100)
    try: offset = S.dec_cursor(g('cursor'))
    except ValueError: raise bad('bad cursor')
    con, dcon = cons()
    try:
        w, p = where(f)
        cond = ('WHERE ' + ' AND '.join(w)) if w else ''
        total = con.execute(f'SELECT count(*) FROM episodes e {cond}', p).fetchone()[0]
        ids = [r[0] for r in con.execute(f'SELECT e.episode_id FROM episodes e {cond} ORDER BY e.t_start, e.session_id, e.n LIMIT ? OFFSET ?', p + [limit, offset])]
        items = [S.episode(con, i, detail, 0, l3_limit, dcon) for i in ids]
        return 200, {'api_version': API_VERSION, 'total': total, 'items': items,
                     'next_cursor': S.enc_cursor(offset + limit) if offset + limit < total else None}
    finally:
        con.close(); dcon and dcon.close()

def get_episode(eid, q):
    g = lambda k: q.get(k, [None])[0]
    detail = detail_of(g('detail'))
    off = int_of(g('l3_offset'), 'l3_offset', 0, None, 0); lim = int_of(g('l3_limit'), 'l3_limit', 1, 500, 50)
    locate(eid.rsplit('#', 1)[0])
    con, dcon = cons()
    try:
        e = S.episode(con, eid, detail, off, lim, dcon)
        if e is None: raise ApiError(404, 'NOT_FOUND', f'episode {eid} not found')
        return 200, e
    finally:
        con.close(); dcon and dcon.close()

def get_session(sid):
    locate(sid)
    con, _ = cons()
    try:
        r = con.execute('SELECT session_id, agent, repo_id, transcript_path, t_start, t_end, episodes, compactions, model_changes FROM sessions WHERE session_id=?', (sid,)).fetchone()
        if not r: raise ApiError(404, 'NOT_FOUND', f'session {sid} not found')
        return 200, {'session_id': r[0], 'agent': r[1], 'repo_id': r[2], 'transcript_path': r[3], 'time': {'start': r[4], 'end': r[5]},
                     'episodes': r[6], 'compactions': json.loads(r[7] or '[]'), 'model_changes': json.loads(r[8] or '[]')}
    finally:
        con.close()

def classify_ep(body):
    if not isinstance(body, dict) or not isinstance(body.get('query'), str) or not body['query'].strip(): raise bad('query (non-empty string) is required')
    return 200, classify(body['query'])[0]

# ---------------------------------------------------------------- HTTP plumbing
class H(BaseHTTPRequestHandler):
    server_version = 'rag-episodes/' + API_VERSION
    def log_message(self, fmt, *a): sys.stderr.write('%s %s\n' % (time.strftime('%H:%M:%S'), fmt % a))
    def send(self, status, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status); self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def run(self, fn):
        try: self.send(*fn())
        except ApiError as e: self.send(e.status, {'error': {'code': e.code, 'message': e.msg, 'retryable': e.retryable}})
        except Exception as e: self.send(500, {'error': {'code': 'INTERNAL', 'message': repr(e), 'retryable': False}})
    def body(self):
        n = int(self.headers.get('Content-Length') or 0)
        try: return json.loads(self.rfile.read(n) or b'{}')
        except Exception: raise bad('body must be JSON')
    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query); path = u.path
        if path == '/v1/episodes': return self.run(lambda: list_episodes(q))
        if path.startswith('/v1/episodes/'): return self.run(lambda: get_episode(unquote(path[len('/v1/episodes/'):]), q))
        if path.startswith('/v1/sessions/'): return self.run(lambda: get_session(unquote(path[len('/v1/sessions/'):])))
        if path == '/v1/categories': return self.run(lambda: (200, [{'code': k, 'label': v} for k, v in CATEGORIES.items()]))
        if path == '/mcp':                             # no SSE stream: the transport spec asks for 405 here
            self.send_response(405); self.send_header('Allow', 'POST'); self.send_header('Content-Length', '0'); self.end_headers(); return
        self.send(404, {'error': {'code': 'NOT_FOUND', 'message': path, 'retryable': False}})
    def do_POST(self):
        path = urlparse(self.path).path
        if path == '/v1/search': return self.run(lambda: search(self.body()))
        if path == '/v1/answer': return self.run(lambda: answer(self.body()))
        if path == '/v1/classify': return self.run(lambda: classify_ep(self.body()))
        if path == '/v1/document_pack': return self.run(lambda: document_pack(self.body()))
        if path == '/mcp': return self.mcp()
        self.send(404, {'error': {'code': 'NOT_FOUND', 'message': path, 'retryable': False}})

    def mcp(self):
        """MCP over HTTP (agentmem/mcp.py): JSON-RPC answers, errors included, are 200; a notification is 202 with no body."""
        from . import mcp as M
        n = int(self.headers.get('Content-Length') or 0)
        try: msg = json.loads(self.rfile.read(n) or b'null')
        except ValueError: return self.send(200, {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'parse error'}})
        out = M.handle(CFG['cfg'], msg)
        if out is None:
            self.send_response(202); self.send_header('Content-Length', '0'); self.end_headers(); return
        self.send(200, out)

def setup(cfg, llm_on=True, dense_on=True, log=True):
    """open every project store and (optionally) its dense indexes; shared by the HTTP server and the MCP stdio server"""
    if cfg.legacy_single():
        raise SystemExit(f'{cfg.root()} holds a single-folder store: run `agentmem split`, or set [data] layout = "single"')
    dict.update(CFG, cfg=cfg, llm=llm_on, log=cfg.root('query_log.jsonl') if (log and cfg['server']['log']) else None)
    STORES.clear(); _where.clear(); _cur.name = None
    from .config import setup_dense
    D = setup_dense(cfg) if dense_on else None
    if D is None: print('dense retrieval off (BM25 only)', flush=True)
    for name, pc in cfg.stores().items():
        ddb = pc.p('decisions.db')
        st = STORES[name] = {'db': pc.p('episodes.db'), 'ddb': ddb if os.path.exists(ddb) else None, 'ep_idx': None, 'dec_idx': None}
        S.connect(st['db']).close()
        if D is not None:
            con = sqlite3.connect(st['db']); dcon = sqlite3.connect(st['ddb']) if st['ddb'] else None
            st['ep_idx'] = D.Index(pc.p('dense.pt'), 'episodes').sync(D.episode_rows(con))
            if dcon: st['dec_idx'] = D.Index(pc.p('dense.pt'), 'decisions').sync(D.decision_rows(dcon))
            con.close(); dcon and dcon.close()

def serve(cfg, host=None, port=None, llm_on=True, dense_on=True, log=True):
    host = host or cfg['server']['host']; port = port or cfg['server']['port']
    setup(cfg, llm_on, dense_on, log)
    print(f'listening on http://{host}:{port}  data={cfg.root()}  projects={sorted(STORES) if cfg.per_project else "(single)"}  '
          f'llm={llm_on}  dense={any(st["ep_idx"] is not None for st in STORES.values())}  log={CFG["log"]}', flush=True)
    ThreadingHTTPServer((host, port), H).serve_forever()
