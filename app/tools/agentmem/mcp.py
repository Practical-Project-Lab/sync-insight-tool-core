"""MCP server: the decision memory as tools an agent (pi plugin, Claude Code, any MCP client) calls while it works.

transports
  stdio : `agentmem mcp` -- one JSON-RPC message per line on stdin, one response per line on stdout (logs go to stderr).
          A client starts it as a subprocess, e.g. `claude mcp add agentmem -- agentmem mcp -c /path/agentmem.toml`.
  http  : `agentmem serve` also answers POST /mcp (one request per POST, stateless), next to the REST API.
protocol
  MCP 2026-07-28 (stateless): server/discover, tools/list, tools/call; params._meta["io.modelcontextprotocol/protocolVersion"]
  names the version. The same rules as the team's handoff harness MCP (rag_db api/HARNESS.md), so one client can use both.
  Older clients that open with `initialize` (2025-06-18 / 2025-11-25) are answered too; for them _meta may be absent.
  An unknown version -> -32022 with data.supported. Notifications (no id) get no response (HTTP 202).
tools (all read-only; names use [a-z_] because Claude-based clients reject dots in tool names)
  memory_ask      what was decided about X and why (answer v10: verified, fails closed, partial matches set apart)  LLM
  memory_search   episodes (one user request + the agent's work) by natural language, BM25 + dense
  memory_episode  one episode with L1 / L2 (code) / L3 (tool calls)
  memory_file     decisions linked to a file (edited in the decision's episode, or named)
  memory_doc_pack handoff-document material per section of the team template T3 (docs/DOCUMENT.md)          LLM
  memory_status   what the store holds and when it was last updated
Results: structuredContent, plus the same JSON as content[0].text. Bad arguments / unavailable features ->
isError: true with structuredContent.error {code, message}.
"""
import json, sys

PROTOCOL_VERSION = '2026-07-28'
LEGACY = ('2025-11-25', '2025-06-18', '2025-03-26')
META_VERSION = 'io.modelcontextprotocol/protocolVersion'
SERVER_INFO = {'name': 'agentmem', 'version': '0.1.0'}
INSTRUCTIONS = ('Decision memory of past coding-agent sessions. Before changing something whose earlier design you do not know, '
                'call memory_ask with the question and what you are about to do (purpose); trust only status found/multiple, '
                'treat partial_candidates as hints. Use memory_search / memory_episode to see the past work itself, '
                'memory_file before editing a file with a history.')

_STR = {'type': 'string'}
_RO = {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False}
TOOLS = [
    {'name': 'memory_ask', 'title': 'Ask the decision memory',
     'description': 'What was decided about something, why, and what it replaced. Returns status found | multiple | not_found | '
                    'partial_only, the decision with its reason, rejected alternatives and replacement history, the verbatim '
                    'quote it came from and the episode_id of that work. Fails closed: not_found rather than a guess.',
     'inputSchema': {'type': 'object', 'additionalProperties': False, 'required': ['question'], 'properties': {
         'question': {**_STR, 'description': 'what you need to know, e.g. "DB 마이그레이션은 어떤 도구로 하기로 했나?"'},
         'purpose': {**_STR, 'description': 'what you are doing right now (helps pick the right decision)'},
         'scope': {**_STR, 'description': 'project name (see memory_status.projects). Required when the memory holds several projects'},
         'k': {'type': 'integer', 'minimum': 1, 'maximum': 10, 'description': 'candidates shown to the answerer (default 5)'}}},
     'annotations': _RO},
    {'name': 'memory_search', 'title': 'Search past episodes',
     'description': 'Episodes (one user request and everything the agent did for it) ranked for a natural-language query. '
                    'Each hit has the request, the final reply, an L1 summary, files and decisions made in it.',
     'inputSchema': {'type': 'object', 'additionalProperties': False, 'required': ['query'], 'properties': {
         'query': _STR,
         'scope': {**_STR, 'description': 'project name. Required when the memory holds several projects'},
         'files': {'type': 'array', 'items': _STR, 'description': 'only episodes that modified one of these files (suffix match)'},
         'limit': {'type': 'integer', 'minimum': 1, 'maximum': 20}}},
     'annotations': _RO},
    {'name': 'memory_episode', 'title': 'Open one episode',
     'description': 'One episode in detail: L1 (request, reply, summary, decisions), L2 (code written), L3 (tool calls, paged).',
     'inputSchema': {'type': 'object', 'additionalProperties': False, 'required': ['episode_id'], 'properties': {
         'episode_id': {**_STR, 'description': '<session_id>#<n>, e.g. from memory_ask answer.evidence.episode_id'},
         'detail': {'type': 'array', 'items': {'enum': ['L1', 'L2', 'L3']}, 'description': 'default ["L1"]'},
         'l3_offset': {'type': 'integer', 'minimum': 0}, 'l3_limit': {'type': 'integer', 'minimum': 1, 'maximum': 200}}},
     'annotations': _RO},
    {'name': 'memory_file', 'title': 'Decisions about a file',
     'description': 'Current decisions linked to a file: edited in the episode the decision was made in, or named in it. '
                    'Each decision carries why and conflicts (open conflicts with other decisions, same shape as memory_ask). '
                    'Call before changing a file whose history you do not know.',
     'inputSchema': {'type': 'object', 'additionalProperties': False, 'required': ['file'], 'properties': {
         'file': {**_STR, 'description': 'basename or path suffix, e.g. "db.py" or "app/db.py"'},
         'scope': {**_STR, 'description': 'project name. Required when the memory holds several projects'},
         'question': {**_STR, 'description': 'optional: order the decisions by relevance to this'},
         'limit': {'type': 'integer', 'minimum': 1, 'maximum': 50}}},
     'annotations': _RO},
    {'name': 'memory_doc_pack', 'title': 'Handoff document material (T3)',
     'description': "Material for a handoff document about one feature, per section of the team's T3 template (기능 요약, 사용자 관점의 "
                    '동작, 내부 처리 흐름, 핵심 코드와 위치, 변경 및 검증, 주의사항과 미확인 정보 + optional API 및 데이터 계약, 설계 의도, 후속 작업). '
                    'Every fact has a source (세션 xxxxxxxx #n or file:Lstart-Lend) and verified / stale flags. It does not include source code: '
                    'read the files under 핵심 코드와 위치 yourself. With render=true also returns prompt_block, the text to append to the '
                    'T3 prompt; with generate=true the server writes the document itself.',
     'inputSchema': {'type': 'object', 'additionalProperties': False, 'required': ['feature'], 'properties': {
         'feature': {**_STR, 'description': 'feature name, e.g. "충돌 감지·해결"'},
         'purpose': {**_STR, 'description': 'handoff situation: who takes over and what they must understand'},
         'scope': {**_STR, 'description': 'project name. Required when the memory holds several projects (unless episode_ids are given)'},
         'files': {'type': 'array', 'items': _STR, 'description': 'files of the feature (narrows episodes and linked decisions)'},
         'episode_ids': {'type': 'array', 'items': _STR, 'maxItems': 10, 'description': 'use these episodes instead of searching'},
         'max_items': {'type': 'integer', 'minimum': 1, 'maximum': 5, 'description': 'episodes taken from the search (default 2)'},
         'render': {'type': 'boolean'}, 'generate': {'type': 'boolean'}}},
     'annotations': _RO},
    {'name': 'memory_status', 'title': 'Memory status',
     'description': 'Projects (scopes) and decision counts, episode counts, open conflicts, last update.',
     'inputSchema': {'type': 'object', 'additionalProperties': False, 'properties': {}},
     'annotations': _RO},
]

class RpcError(Exception):
    def __init__(self, code, message, data=None): super().__init__(message); self.code, self.message, self.data = code, message, data

class ToolError(Exception):
    def __init__(self, code, message): super().__init__(message); self.code, self.message = code, message

def _api(fn, *a):
    """call a server.py handler and turn its ApiError into a tool error"""
    from . import server as SV
    try: return fn(*a)[1]
    except SV.ApiError as e: raise ToolError(e.code, e.msg)

def call_tool(cfg, name, args):
    from . import server as SV
    if name == 'memory_ask':
        return _api(SV.answer, {'query': args.get('question'), 'purpose': args.get('purpose'), 'scope': args.get('scope'),
                                'k': args.get('k'), 'caller': 'mcp'})
    if name == 'memory_search':
        f = {'repo_id': args['scope']} if args.get('scope') else {}
        if args.get('files'): f['files'] = args['files']
        out = _api(SV.search, {'query': args.get('query'), 'category_mode': 'ignore', 'limit': args.get('limit', 5), 'filters': f, 'caller': 'mcp'})
        return {'results': out['results'], 'index': out['index']}
    if name == 'memory_episode':
        if not isinstance(args.get('episode_id'), str): raise ToolError('INVALID_ARGUMENT', 'episode_id (string) is required')
        q = {'detail': [','.join(args.get('detail') or ['L1'])]}
        for k in ('l3_offset', 'l3_limit'):
            if args.get(k) is not None: q[k] = [str(args[k])]
        return _api(SV.get_episode, args['episode_id'], q)
    if name == 'memory_file':
        import sqlite3
        from . import answer as Q
        if not isinstance(args.get('file'), str) or not args['file'].strip(): raise ToolError('INVALID_ARGUMENT', 'file (string) is required')
        try: SV.select(args.get('scope'))
        except SV.ApiError as e: raise ToolError(e.code, e.msg)
        if not SV.CFG['ddb']: raise ToolError('INDEX_UNAVAILABLE', 'no decision store yet: run agentmem update')
        con = sqlite3.connect(SV.CFG['ddb'])
        try:
            rows = Q.by_file(con, args['file'].strip(), args.get('question'), limit=int(args.get('limit') or 20))
            return {'file': args['file'], 'decisions': [dict(r, why=Q.why_block(con, r['id'])['spec_line'], conflicts=Q.conflicts(con, r['id'])) for r in rows]}
        finally: con.close()
    if name == 'memory_doc_pack':
        return _api(SV.document_pack, dict(args, caller='mcp'))
    if name == 'memory_status':
        from .pipeline import status
        return status(cfg)
    raise ToolError('NOT_FOUND', f'unknown tool {name}')

def handle(cfg, msg):
    """one JSON-RPC message -> response dict, or None for a notification"""
    if not isinstance(msg, dict) or msg.get('jsonrpc') != '2.0' or not isinstance(msg.get('method'), str):
        return {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32600, 'message': 'invalid JSON-RPC 2.0 request'}}
    rid, method, params = msg.get('id'), msg['method'], msg.get('params') or {}
    if rid is None: return None
    try:
        if not isinstance(params, dict): raise RpcError(-32602, 'params must be an object')
        version = (params.get('_meta') or {}).get(META_VERSION)
        if version is not None and version != PROTOCOL_VERSION and version not in LEGACY:
            raise RpcError(-32022, f'unsupported protocol version {version}', {'supported': [PROTOCOL_VERSION, *LEGACY]})
        if method == 'initialize':                       # pre-2026 clients
            want = params.get('protocolVersion')
            result = {'protocolVersion': want if want in LEGACY else LEGACY[0], 'capabilities': {'tools': {'listChanged': False}},
                      'serverInfo': SERVER_INFO, 'instructions': INSTRUCTIONS}
        elif method == 'server/discover':
            result = {'supportedVersions': [PROTOCOL_VERSION, *LEGACY], 'capabilities': {'tools': {'listChanged': False}},
                      'serverInfo': SERVER_INFO, 'instructions': INSTRUCTIONS}
        elif method == 'ping': result = {}
        elif method == 'tools/list': result = {'tools': TOOLS}
        elif method == 'tools/call':
            name, args = params.get('name'), params.get('arguments') or {}
            if not isinstance(args, dict): raise RpcError(-32602, 'arguments must be an object')
            if name not in {t['name'] for t in TOOLS}: raise RpcError(-32602, f'unknown tool {name}')
            try: out, err = call_tool(cfg, name, args), False
            except ToolError as e: out, err = {'error': {'code': e.code, 'message': e.message}}, True
            result = {'content': [{'type': 'text', 'text': json.dumps(out, ensure_ascii=False, default=str)}], 'structuredContent': out, 'isError': err}
        else: raise RpcError(-32601, f'method not found: {method}')
        return {'jsonrpc': '2.0', 'id': rid, 'result': result}
    except RpcError as e:
        err = {'code': e.code, 'message': e.message, **({'data': e.data} if e.data is not None else {})}
        return {'jsonrpc': '2.0', 'id': rid, 'error': err}
    except Exception as e:
        return {'jsonrpc': '2.0', 'id': rid, 'error': {'code': -32603, 'message': repr(e)[:300]}}

def stdio(cfg, llm_on=True, dense_on=True, log=True):
    """newline-delimited JSON-RPC on stdin/stdout. Everything else the process prints goes to stderr."""
    from . import server as SV
    out = sys.stdout; sys.stdout = sys.stderr            # model loading / pipeline logs must not corrupt the protocol stream
    SV.setup(cfg, llm_on, dense_on, log)
    for line in sys.stdin:
        if not line.strip(): continue
        try: msg = json.loads(line)
        except ValueError: resp = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'parse error'}}
        else: resp = handle(cfg, msg)
        if resp is not None: out.write(json.dumps(resp, ensure_ascii=False, default=str) + '\n'); out.flush()
