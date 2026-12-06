"""Episode builder: raw agent transcript -> episodes in the shape of the API's `Episode` (api/openapi.yaml).

episode = one real user request -> everything the agent did until the next real user request.
Deterministic fields (no LLM): project path, timestamps, turns, L2 code, L3 tool calls, modification history,
final agent reply, agent kind / model, compactions.
LLM fields (Haiku, one call per batch): L1 summary, category (fixed list).

transcript formats (auto-detected):
  claude-code : ~/.claude/projects/<dir>/<session>.jsonl  (also SWE-chat transcripts)
  omp         : ~/.omp/agent/sessions/**.jsonl            (entries: session / message / compaction / model_change)
  codex       : ~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl  (openai/codex CLI; {timestamp, type, payload} lines, see build_codex)
  pi          : ~/.pi/agent/sessions/--<cwd>--/*.jsonl    (badlogic/pi-mono; omp's parent format, entries form an id/parentId
                tree: only the active branch is read; model_change = {provider, modelId}; `bashExecution` / `custom`
                messages are not user instructions)

usage: .venv/bin/python episodes.py RAW.jsonl [--repo owner/name] [--llm] [--with-session] > episodes.json
  default output : [Episode, ...]
  --with-session : {"session": Session, "episodes": [Episode, ...]}  (compactions, model changes; see Session in openapi)
"""
import datetime, json, os, re, sys, argparse, collections
from .mask import mask_deep

CATEGORIES = {  # fixed list shared by query classification and episode classification
    'feature': '기능 구현', 'bugfix': '버그 수정', 'refactor': '리팩터링', 'test': '테스트',
    'config': '설정·환경', 'docs': '문서', 'research': '조사·분석', 'review': '리뷰·PR', 'ops': '배포·운영'}
EDIT_TOOLS = {'Edit', 'MultiEdit', 'Write', 'NotebookEdit'}
OMP_EDIT_TOOLS = {'edit', 'multiedit', 'write', 'apply_patch'}
SHELL_TOOLS = {'Bash', 'bash', 'shell'}
CHECK_CMD = re.compile(r'\b(dotnet (build|test|run)|pytest|npm (run )?(test|build|lint)|pnpm (test|build)|yarn (test|build)|tsc\b|cargo (build|test)|go (build|test)|make\b|ruff|mypy|eslint)')
L3_CAP = 2000            # per string value inside a tool input / per tool result
REPLY_TAIL = 4000        # final_reply keeps the END of a long reply (the conclusion)
# user-role records that are harness messages, not something the user typed (same list as handoff sources/claude_code.py)
SYNTHETIC_PREFIXES = (
    '<command-', '<local-command', '<task-notification>', '<system-reminder>', 'Caveat:',
    'This session is being continued from a previous conversation',   # compaction resume summary
    '[Request interrupted',
    '<teammate-message')     # Claude Code agent team: a message from a peer agent, not the user (rag_db #12)

LANG = {'.cs': 'c_sharp', '.py': 'python', '.ts': 'typescript', '.tsx': 'tsx', '.js': 'typescript', '.jsx': 'tsx'}
def unified(patch):
    out = []
    for h in patch or []:
        out.append(f"@@ -{h['oldStart']},{h['oldLines']} +{h['newStart']},{h['newLines']} @@")
        out += h.get('lines', [])
    return '\n'.join(out)

def cap(x, n=L3_CAP):
    """text cap for tool RESULTS: (text, truncated)."""
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
    return (s[:n], len(s) > n)

def cap_input(x, n=L3_CAP, path=''):
    """tool INPUT cap that keeps the object: only string values longer than n are cut (issue #2/#3).
    -> (capped copy, [dotted paths of the cut fields])"""
    if isinstance(x, str):
        return (x[:n], [path or '$']) if len(x) > n else (x, [])
    if isinstance(x, dict):
        out, cut = {}, []
        for k, v in x.items():
            out[k], c = cap_input(v, n, f'{path}.{k}' if path else str(k)); cut += c
        return out, cut
    if isinstance(x, list):
        out, cut = [], []
        for i, v in enumerate(x):
            y, c = cap_input(v, n, f'{path}[{i}]'); out.append(y); cut += c
        return out, cut
    return x, []

def _text_blocks(c):
    if isinstance(c, str): return c
    return '\n'.join(b.get('text', '') for b in c or [] if isinstance(b, dict) and b.get('type') == 'text')

def is_real_prompt(d):
    """text of a user record that opens an episode, or None (tool results, meta, harness messages, sidechains)."""
    if d.get('type') != 'user' or d.get('isMeta') or d.get('isSidechain') or d.get('isCompactSummary'): return None
    t = _text_blocks((d.get('message') or {}).get('content')).strip()
    if not t or t.startswith(SYNTHETIC_PREFIXES): return None
    t = re.sub(r'<system-reminder>[\s\S]*?</system-reminder>', '', t).strip()
    if not t or t.startswith(SYNTHETIC_PREFIXES): return None
    return t

def detect_format(raw_path):
    """claude-code | omp | pi | codex. pi: under ~/.pi/agent/, or a model_change with modelId, or a versioned session header
    whose entries carry parentId (omp entries do not). codex: {timestamp, type, payload} lines (session_meta, response_item, ...)."""
    pi_path = '/.pi/agent/' in raw_path.replace(os.sep, '/')
    sessionish = versioned = parent = False
    with open(raw_path, encoding='utf-8', errors='replace') as fh:
        for i, line in enumerate(fh):
            if i > 50: break
            try: d = json.loads(line)
            except Exception: continue
            if not isinstance(d, dict): continue
            if 'payload' in d and d.get('type') in ('session_meta', 'turn_context', 'response_item', 'event_msg', 'compacted'): return 'codex'
            if d.get('type') == 'model_change' and 'modelId' in d: return 'pi'
            if d.get('type') == 'session' and 'version' in d: versioned = True
            if 'parentId' in d: parent = True
            if d.get('type') in ('session', 'model_change', 'compaction') or (d.get('type') == 'message' and isinstance(d.get('message'), dict) and 'role' in d['message']):
                sessionish = True
            elif not sessionish and d.get('type') in ('user', 'assistant', 'summary', 'system', 'file-history-snapshot'): return 'claude-code'
    if sessionish: return 'pi' if pi_path or (versioned and parent) else 'omp'
    return 'claude-code'

def _new_episode(sid, n, prompt, ts, seq, model, steering=False):
    return {'episode_id': f'{sid}#{n}', 'session_id': sid, 'prompt': prompt, 'steering': steering,
            'cwd': collections.Counter(), 'ts': [ts, ts], 'seq': [seq, seq], 'user_msgs': 1, 'assistant_ids': set(),
            'interrupts': 0, 'final_text': '', 'L3': [], 'L2': [], 'mods': [],
            'models': collections.Counter(), 'model_at_start': model, 'compactions': []}

def _l3(useq, ts, name, inp, res, is_err):
    ri, rt = cap(res); ii, cut = cap_input(inp)
    return {'seq': useq, 'ts': ts, 'tool': name, 'is_mcp': name.startswith('mcp__'),
            'input': ii, 'input_truncated': bool(cut), **({'input_truncated_fields': cut} if cut else {}),
            'result': {'is_error': is_err, 'content': ri, 'truncated': rt}}

def _check(cur, useq, ts, cmd, out, is_err):
    if not CHECK_CMD.search(cmd or ''): return
    failed = is_err or bool(re.search(r'\b(error|failed|FAIL)\b', (out or '')[-3000:]))
    cur['mods'].append({'seq': useq, 'ts': ts, 'kind': 'check', 'command': cmd[:200], 'outcome': 'failed' if failed else 'passed'})

def build_claude_code(lines, sid):
    eps, cur, pending, model, compactions, model_changes = [], None, {}, None, [], []
    for seq, d in enumerate(lines):
        t = d.get('type')
        if t == 'system' and d.get('subtype') == 'compact_boundary':
            compactions.append(d.get('timestamp'))
            if cur: cur['compactions'].append(d.get('timestamp'))
            continue
        if t not in ('user', 'assistant') or d.get('isSidechain'): continue
        msg = d.get('message') or {}
        if t == 'assistant':
            m = msg.get('model')
            if m and not m.startswith('<') and m != model:
                model = m; model_changes.append({'ts': d.get('timestamp'), 'model': m})
        prompt = is_real_prompt(d)
        if prompt is not None:
            cur = _new_episode(sid, len(eps) + 1, prompt, d.get('timestamp'), seq, model); eps.append(cur)
        if cur is None: continue
        if d.get('cwd'): cur['cwd'][d['cwd']] += 1
        if d.get('timestamp'): cur['ts'][1] = d['timestamp']
        cur['seq'][1] = seq
        c = msg.get('content')
        if t == 'assistant':
            if d.get('isMeta'): continue
            cur['assistant_ids'].add(msg.get('id') or d.get('uuid'))
            if model: cur['models'][model] += 1
            for b in c if isinstance(c, list) else []:
                if b.get('type') == 'text' and b.get('text', '').strip(): cur['final_text'] = b['text']
                if b.get('type') == 'tool_use':
                    pending[b['id']] = (b['name'], b.get('input', {}), d.get('timestamp'), seq)
            continue
        if isinstance(c, str):
            if c.startswith('[Request interrupted'): cur['interrupts'] += 1
            continue
        if not isinstance(c, list): continue
        for b in c:
            if not isinstance(b, dict): continue
            if b.get('type') == 'text' and b.get('text', '').startswith('[Request interrupted'): cur['interrupts'] += 1
            if b.get('type') != 'tool_result': continue
            name, inp, ts, useq = pending.pop(b.get('tool_use_id'), ('?', {}, d.get('timestamp'), seq))
            res = b.get('content'); res = res if isinstance(res, str) else '\n'.join(x.get('text', '') for x in res or [] if isinstance(x, dict))
            is_err = bool(b.get('is_error'))
            cur['L3'].append(_l3(useq, ts, name, inp, res, is_err))
            u = d.get('toolUseResult') if isinstance(d.get('toolUseResult'), dict) else {}
            if name in EDIT_TOOLS:
                fp = u.get('filePath') or inp.get('file_path') or inp.get('notebook_path')
                k = sum(1 for m in cur['mods'] if m.get('file') == fp) + 1
                kind = 'plan_edit' if '/.claude/plans/' in (fp or '') else ('edit' if name != 'Write' else 'write')
                rec = {'seq': useq, 'ts': ts, 'kind': kind, 'file': fp, 'attempt': k,
                       'outcome': 'error' if is_err else ('user_modified' if u.get('userModified') else 'applied')}
                if is_err: rec['error'] = cap(res)[0][:300]
                cur['mods'].append(rec)
                if not is_err and u.get('structuredPatch') is not None:
                    patch = u['structuredPatch']
                    new = (u.get('content') or inp.get('content')) if name == 'Write' else None
                    cur['L2'].append({'file': fp, 'language': LANG.get(os.path.splitext(fp or '')[1].lower()), 'op': 'write' if name == 'Write' else 'edit',
                                      'diff': unified(patch) if patch else None,
                                      'snippet': (u.get('newString') if name != 'Write' else (new or '')[:1500])})
            elif name in SHELL_TOOLS:
                out = ((u.get('stdout') or '') + (u.get('stderr') or '')) if u else cap(res)[0]
                _check(cur, useq, ts, str(inp.get('command', '')), out, is_err)
    return eps, {'compactions': compactions, 'model_changes': model_changes}

def active_branch(lines):
    """pi: entries form a tree (id / parentId); /tree and /fork leave abandoned branches in the file. Keep the branch from
    the root to the last entry, as pi itself rebuilds the context. Entries without an id (the session header) are kept."""
    by_id = {d['id']: d for d in lines if d.get('id')}
    last = next((d for d in reversed(lines) if d.get('id')), None)
    if last is None or not any('parentId' in d for d in lines): return lines
    keep = set()
    while last is not None and id(last) not in keep: keep.add(id(last)); last = by_id.get(last.get('parentId'))
    return [d for d in lines if d.get('type') == 'session' or not d.get('id') or id(d) in keep]

def pi_to_omp(lines):
    """pi entries -> the omp shape build_omp reads: active branch only, model as provider/modelId, a model change
    recorded when an assistant message names a different model"""
    out, model = [], None
    for d in active_branch(lines):
        if d.get('type') == 'model_change':
            model = '/'.join(x for x in (d.get('provider'), d.get('modelId') or d.get('model')) if x)
            out.append(dict(d, model=model)); continue
        m = d.get('message')
        if d.get('type') == 'message' and isinstance(m, dict) and m.get('role') == 'assistant' and m.get('model'):
            mm = '/'.join(x for x in (m.get('provider'), m['model']) if x)
            if mm != model: model = mm; out.append({'type': 'model_change', 'timestamp': d.get('timestamp'), 'model': mm})
        out.append(d)
    return out

def build_omp(lines, sid):
    """omp session JSONL. Format follows handoff sources/omp.py: toolCall / toolResult linked by id;
    compaction and model_change are separate entries; a user message with `steering` is input injected mid-task.
    The working directory is recorded once, in the session header (rag_db #13). Roles other than user / assistant /
    toolResult (pi: bashExecution, custom) are skipped."""
    eps, cur, pending, model, compactions, model_changes, cwd = [], None, {}, None, [], [], None
    for seq, d in enumerate(lines):
        kind, ts = d.get('type'), d.get('timestamp')
        if kind == 'session': sid = d.get('id', sid); cwd = d.get('cwd') or cwd; continue
        if kind == 'compaction':
            compactions.append(ts)
            if cur: cur['compactions'].append(ts)
            continue
        if kind == 'model_change':
            model = d.get('model'); model_changes.append({'ts': ts, 'model': model}); continue
        msg = d.get('message')
        if kind != 'message' or not isinstance(msg, dict): continue
        role = msg.get('role')
        if role == 'user':
            text = _text_blocks(msg.get('content')).strip()
            if not text or text.startswith(SYNTHETIC_PREFIXES): continue
            cur = _new_episode(sid, len(eps) + 1, text, ts, seq, model, steering=bool(msg.get('steering'))); eps.append(cur)
            if d.get('cwd') or cwd: cur['cwd'][d.get('cwd') or cwd] += 1
            continue
        if cur is None: continue
        if ts: cur['ts'][1] = ts
        cur['seq'][1] = seq
        if role == 'assistant':
            cur['assistant_ids'].add(d.get('id') or seq)
            if model: cur['models'][model] += 1
            text = _text_blocks(msg.get('content'))
            if text.strip(): cur['final_text'] = text
            for b in msg.get('content') or []:
                if isinstance(b, dict) and b.get('type') == 'toolCall':
                    pending[b.get('id', '')] = (b.get('name', ''), b.get('arguments') or {}, ts, seq)
        elif role == 'toolResult':
            name, inp, cts, useq = pending.pop(msg.get('toolCallId', ''), ('?', {}, ts, seq))
            res = _text_blocks(msg.get('content')); is_err = bool(msg.get('isError'))
            cur['L3'].append(_l3(useq, cts, name, inp, res, is_err))
            if name.lower() in OMP_EDIT_TOOLS:
                fp = inp.get('path') or inp.get('file_path') or inp.get('filePath')
                k = sum(1 for m in cur['mods'] if m.get('file') == fp) + 1
                cur['mods'].append({'seq': useq, 'ts': cts, 'kind': 'write' if name.lower() == 'write' else 'edit', 'file': fp, 'attempt': k,
                                    'outcome': 'error' if is_err else 'applied', **({'error': res[:300]} if is_err else {})})
            elif name in SHELL_TOOLS:
                _check(cur, useq, cts, str(inp.get('command', '')), res, is_err)
    return eps, {'compactions': compactions, 'model_changes': model_changes, 'session_id': sid}

# ---------------------------------------------------------------- Codex (openai/codex CLI rollouts)
# ~/.codex/sessions/YYYY/MM/DD/rollout-<ts>-<uuid>.jsonl, lines {timestamp, type, payload}. Three generations seen:
#   1  response_item function_call exec_command | shell_command | shell (+ write_stdin), custom_tool_call apply_patch;
#      event_msg user_message / agent_message / exec_command_end / patch_apply_end
#   2  "code mode": custom_tool_call exec (JavaScript calling tools.exec_command / apply_patch), event_msg patch_apply_end
#   3  event_msg item_completed with typed items: UserMessage, AgentMessage, CommandExecution, FileChange, ContextCompaction
# Requests come from what the user typed (event_msg user_message, else UserMessage items); response_item user messages
# also carry injected context (AGENTS.md, environment, permissions) and are used only when neither exists.
CODEX_INJECTED = ('<environment_context', '<user_instructions', '# AGENTS.md', '<INSTRUCTIONS>', '<permissions', '<collaboration_mode',
                  '<user_shell_command', '<skill', '<codex_internal', '<turn_aborted', '<subagent_notification', '<goal_context')
TOOL_ITEMS = ('function_call', 'custom_tool_call', 'local_shell_call', 'function_call_output', 'custom_tool_call_output')
CODEX_SHELL = {'exec_command', 'shell_command', 'shell', 'local_shell_call', 'container.exec'}

MEM_CITE = re.compile(r'\s*<oai-mem-citation>[\s\S]*?</oai-mem-citation>\s*')

def _codex_text(content):
    """text of a content list. Block types differ by generation: input_text / output_text (response items), Text / text
    (typed items: codex-rs protocol items.rs serializes AgentMessageContent::Text as "Text")."""
    t = '\n'.join(b.get('text', '') for b in content or []
                  if isinstance(b, dict) and str(b.get('type', '')).lower() in ('input_text', 'output_text', 'text'))
    return MEM_CITE.sub('\n', t).strip()          # memory citations Codex appends to replies

def _codex_output(out):
    """function_call_output.output -> (text, is_error). Plain text ("Process exited with code N") or JSON {output, metadata}"""
    meta = {}
    if isinstance(out, dict): text, meta = out.get('output') or out.get('content') or '', out.get('metadata') or {}
    else:
        text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
        if text.startswith('{'):
            try:
                j = json.loads(text)
                if isinstance(j, dict) and 'output' in j: text, meta = str(j.get('output') or ''), j.get('metadata') or {}
            except ValueError: pass
    code = meta.get('exit_code')
    if code is None:
        m = re.search(r'(?:Process exited with code|Exit code:)\s*(-?\d+)', text[:400])
        code = int(m.group(1)) if m else None
    return text, bool(code) or bool(meta.get('success') is False)

def _codex_args(p):
    if p.get('type') == 'custom_tool_call':
        x = p.get('input') or ''
        return {'patch': x} if p.get('name') == 'apply_patch' else {'code': x} if p.get('name') == 'exec' else {'input': x}
    if p.get('type') == 'local_shell_call': return dict((p.get('action') or {}))
    a = p.get('arguments')
    try: return json.loads(a) if isinstance(a, str) else (a or {})
    except ValueError: return {'arguments': a}

def _patch_files(patch):
    """apply_patch text -> [(path, op, body)] (op: add | update | delete; body: that file's hunk lines, a diff)"""
    heads = list(re.finditer(r'^\*\*\* (Add|Update|Delete) File: (.+)$', patch or '', re.M))
    out = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(patch)
        body = re.sub(r'\n?\*\*\* End (Patch|of File)\s*$', '', patch[m.end():end].strip('\n'))
        out.append((m.group(2).strip(), m.group(1).lower(), body))
    return out

def codex_subagent(lines):
    """a session Codex started for itself (session_meta.source = {"subagent": ...}, e.g. guardian review): not the user's"""
    meta = next((d.get('payload') for d in lines if d.get('type') == 'session_meta' and isinstance(d.get('payload'), dict)), {}) or {}
    return isinstance(meta.get('source'), dict) and 'subagent' in meta['source']

SAME_WINDOW_S = 15
def _secs(ts):
    try: return datetime.datetime.fromisoformat((ts or '').replace('Z', '+00:00')).timestamp()
    except ValueError: return None

def codex_stream(lines):
    """the conversation as one ordered list, whatever mix of log generations the file holds (a session resumed by a newer
    Codex appends newer records). -> (records, dropped)
      records : [{seq, ts, kind: user | assistant | abort, text, phase}] -- requests the user typed (user_message events,
                UserMessage items, response_item user messages that are not injected context), replies (response_item
                assistant messages, AgentMessage items, agent_message events), aborted turns. The same text recorded by
                two generations (within SAME_WINDOW_S seconds) counts once.
      dropped : [(from_seq, to_seq)] turns undone by thread_rolled_back {num_turns}; their records are left out, and
                build_codex skips every line in these ranges (tool calls, edits)."""
    P = lambda d: d.get('payload') if isinstance(d.get('payload'), dict) else {}
    ev = lambda d: P(d).get('type') if d.get('type') == 'event_msg' else None
    typed = lambda d: ev(d) == 'user_message' or (ev(d) == 'item_completed' and (P(d).get('item') or {}).get('type') == 'UserMessage')
    # turns start at task_started (turn_context in logs without it). In a turn that has a typed record (user_message
    # event, UserMessage item), response_item user messages are model input -- copies or injected context -- not requests.
    start = 'task_started' if any(ev(d) == 'task_started' for d in lines) else 'turn_context'
    turn_of, n, with_typed, turn_start = [], 0, set(), {0: 0}
    for seq, d in enumerate(lines):
        if ev(d) == start or (start == 'turn_context' and d.get('type') == 'turn_context'): n += 1; turn_start[n] = seq
        turn_of.append(n)
        if typed(d): with_typed.add(n)
    raw = []
    for seq, d in enumerate(lines):
        t, p, ts = d.get('type'), P(d), d.get('timestamp')
        et = p.get('type') if t == 'event_msg' else None
        it = (p.get('item') or {}) if et == 'item_completed' else {}
        rec = None
        if et == 'user_message': rec = ('user', p.get('message') or '', None)
        elif it.get('type') == 'UserMessage': rec = ('user', _codex_text(it.get('content')), None)
        elif t == 'response_item' and p.get('type') == 'message' and p.get('role') == 'user':
            if turn_of[seq] in with_typed: continue
            rec = ('user', _codex_text(p.get('content')), None)
        elif t == 'response_item' and p.get('type') == 'message' and p.get('role') == 'assistant': rec = ('assistant', _codex_text(p.get('content')), p.get('phase'))
        elif it.get('type') == 'AgentMessage': rec = ('assistant', _codex_text(it.get('content')), it.get('phase'))
        elif et == 'agent_message': rec = ('assistant', MEM_CITE.sub('\n', p.get('message') or '').strip(), p.get('phase'))
        elif et == 'turn_aborted': rec = ('abort', p.get('reason') or '', None)
        elif et == 'thread_rolled_back': rec = ('rollback', int(p.get('num_turns') or 0), None)
        if rec is None: continue
        kind, text, phase = rec
        if kind == 'user':
            text = (text or '').strip()
            if not text or text.startswith(CODEX_INJECTED + SYNTHETIC_PREFIXES): continue
        if kind == 'assistant' and not text: continue
        raw.append({'seq': seq, 'ts': ts, 'kind': kind, 'text': text, 'phase': phase, 'turn': turn_of[seq]})
    out, dropped, users = [], [], []
    for r in raw:
        if r['kind'] == 'rollback':
            n = r['text']
            if n <= 0 or not users: continue
            u = users[-n] if n <= len(users) else users[0]
            prev = max([x for x in users if x < u], default=None)
            # the whole turn (its task_started / turn_context lines too), unless an earlier request shares that turn
            start = u if prev is not None and turn_of[prev] == turn_of[u] else turn_start[turn_of[u]]
            out = [x for x in out if x['seq'] < start]; users = [u for u in users if u < start]
            dropped.append((start, r['seq'])); continue
        if r['kind'] in ('user', 'assistant'):                    # the same message written by two log generations
            t0 = _secs(r['ts'])                                   # (same turn only: a repeated request is a new turn)
            twin = next((x for x in reversed(out[-8:]) if x['kind'] == r['kind'] and x['text'] == r['text'] and x['turn'] == r['turn']
                         and (t0 is None or _secs(x['ts']) is None or abs(t0 - _secs(x['ts'])) <= SAME_WINDOW_S)), None)
            if twin is not None:
                between = [x for x in out if x['seq'] > twin['seq']]
                if r['kind'] == 'assistant' or not any(x['kind'] == 'user' for x in between): continue
        out.append(r)
        if r['kind'] == 'user': users.append(r['seq'])
    return out, dropped

def codex_requests(lines):
    """[(seq, ts, text)] of what the user typed (codex_stream)"""
    return [(r['seq'], r['ts'], r['text']) for r in codex_stream(lines)[0] if r['kind'] == 'user']

def build_codex(lines, sid):
    eps, cur, pending, model, compactions, model_changes, cwd = [], None, {}, None, [], [], None
    if codex_subagent(lines):
        meta = next((d['payload'] for d in lines if d.get('type') == 'session_meta'), {})
        return [], {'compactions': [], 'model_changes': [], 'session_id': meta.get('id') or sid, 'subagent': True}
    P = lambda d: d.get('payload') if isinstance(d.get('payload'), dict) else {}
    ev = lambda d: P(d).get('type') if d.get('type') == 'event_msg' else None
    stream, dropped = codex_stream(lines)
    at = {r['seq']: r for r in stream}
    gone = lambda seq: any(a <= seq <= b for a, b in dropped)
    patched = {P(d).get('call_id') for d in lines if ev(d) == 'patch_apply_end'}            # apply_patch calls with a result event
    changes_at = [seq for seq, d in enumerate(lines) if ev(d) == 'item_completed' and (P(d).get('item') or {}).get('type') == 'FileChange']
    reported = lambda cid, a, b: cid in patched or any(a < x < b for x in changes_at)        # Codex recorded this call's edit itself
    def mod(seq, ts, path, op, ok, diff=None, err=None):
        k = sum(1 for m in cur['mods'] if m.get('file') == path) + 1
        cur['mods'].append({'seq': seq, 'ts': ts, 'kind': 'write' if op == 'add' else 'edit', 'file': path, 'attempt': k,
                            'outcome': 'applied' if ok else 'error', **({'error': (err or '')[:300]} if not ok else {})})
        if ok and diff is not None:
            cur['L2'].append({'file': path, 'language': LANG.get(os.path.splitext(path or '')[1].lower()), 'op': 'write' if op == 'add' else 'edit',
                              'diff': diff, 'snippet': None})
    def recorded_patch(seq, ts, changes, ok, err):
        """an edit Codex recorded without a visible apply_patch call (FileChange item, code-mode patch_apply_end)"""
        for path, ch in (changes or {}).items():
            ch = ch if isinstance(ch, dict) else {}
            mod(seq, ts, path, ch.get('type') or 'update', ok, ch.get('unified_diff') or ch.get('content'), err)
    for seq, d in enumerate(lines):
        t, p, ts = d.get('type'), P(d), d.get('timestamp')
        if t == 'session_meta':
            sid = p.get('id') or sid; cwd = p.get('cwd') or cwd; continue
        if t == 'turn_context':
            cwd = p.get('cwd') or cwd
            if p.get('model') and p['model'] != model: model = p['model']; model_changes.append({'ts': ts, 'model': model})
            continue
        if gone(seq): continue                                      # rolled back
        if t == 'compacted' or ev(d) == 'context_compacted' or (ev(d) == 'item_completed' and (p.get('item') or {}).get('type') == 'ContextCompaction'):
            if not compactions or compactions[-1] != ts: compactions.append(ts)
            if cur and (not cur['compactions'] or cur['compactions'][-1] != ts): cur['compactions'].append(ts)
            continue
        r = at.get(seq)
        if r and r['kind'] == 'user':
            cur = _new_episode(sid, len(eps) + 1, r['text'], ts, seq, model); eps.append(cur)
            cur.update(final_answer=False, progress='', aborted=False)
            if cwd: cur['cwd'][cwd] += 1
            continue
        if cur is None: continue
        if r or (t == 'response_item' and p.get('type') in TOOL_ITEMS) or ev(d) == 'patch_apply_end' or \
           (ev(d) == 'item_completed' and (p.get('item') or {}).get('type') in ('FileChange', 'CommandExecution')):
            if ts: cur['ts'][1] = ts                                # the turn ends at its last reply / tool record, not at
            cur['seq'][1] = seq                                     # bookkeeping events before the next request
        if r and r['kind'] == 'assistant':
            cur['assistant_ids'].add(seq)
            if model: cur['models'][model] += 1
            if r['phase'] == 'commentary': cur['progress'] = r['text']     # progress note, not the answer
            else: cur['final_text'] = r['text']; cur['final_answer'] = r['phase'] == 'final_answer'
            continue
        if r and r['kind'] == 'abort':
            cur['interrupts'] += 1; cur['aborted'] = True
            if not cur['final_answer']: cur['final_text'] = ''            # what came before the stop was not an answer
            continue
        # tool calls
        if t == 'response_item' and p.get('type') in ('function_call', 'custom_tool_call', 'local_shell_call'):
            pending[p.get('call_id') or p.get('id')] = (p.get('name') or p['type'], _codex_args(p), ts, seq); continue
        if t == 'response_item' and p.get('type') in ('function_call_output', 'custom_tool_call_output'):
            name, inp, cts, useq = pending.pop(p.get('call_id'), ('?', {}, ts, seq))
            res, is_err = _codex_output(p.get('output'))
            if name == 'apply_patch' and re.search(r'(?i)\b(error|failed|invalid patch)\b', res[:300]) and 'Success' not in res[:40]: is_err = True
            cur['L3'].append(_l3(useq, cts, name, inp, res, is_err))
            if name == 'apply_patch' and not reported(p.get('call_id'), useq, seq):
                for path, op, body in _patch_files(inp.get('patch')): mod(useq, cts, path, op, not is_err, body, err=res)
            elif name in CODEX_SHELL:
                c = inp.get('cmd') or inp.get('command') or ''
                _check(cur, useq, cts, ' '.join(c) if isinstance(c, list) else str(c), res, is_err)
            continue
        if ev(d) == 'patch_apply_end':
            c = pending.get(p.get('call_id'))                      # the apply_patch call it reports on (its output may come later)
            if c is None:
                c = next(((x['tool'], x['input'], x['ts'], x['seq']) for x in reversed(cur['L3']) if x['tool'] == 'apply_patch'), None)
            ok = bool(p.get('success', True))
            if c and c[0] == 'apply_patch':
                for path, ch in (p.get('changes') or {}).items():
                    ch = ch if isinstance(ch, dict) else {}
                    mod(c[3], ts, path, ch.get('type') or 'update', ok, ch.get('unified_diff') or ch.get('content'), p.get('stderr'))
            else: recorded_patch(seq, ts, p.get('changes'), ok, p.get('stderr'))       # code mode: applied from inside exec
            continue
        if ev(d) == 'item_completed':
            it = p.get('item') or {}
            if it.get('type') == 'FileChange':
                recorded_patch(seq, ts, it.get('changes'), it.get('status') in (None, 'completed'), it.get('stderr'))
            elif it.get('type') == 'CommandExecution':
                c = it.get('command'); cmd = ' '.join(c) if isinstance(c, list) else str(c or '')
                for pc in it.get('parsed_cmd') or []:
                    if isinstance(pc, dict) and pc.get('cmd'): cmd = pc['cmd']; break
                out = it.get('aggregated_output') or ((it.get('stdout') or '') + (it.get('stderr') or ''))
                is_err = bool(it.get('exit_code')) or it.get('status') == 'failed'
                cur['L3'].append(_l3(seq, ts, 'exec_command', {'cmd': cmd, 'workdir': it.get('cwd')}, out, is_err))
                _check(cur, seq, ts, cmd, out, is_err)
    for e in eps:
        if not e['final_text'] and not e['aborted']: e['final_text'] = e['progress']   # a turn that only left progress notes
        for k in ('final_answer', 'progress', 'aborted'): e.pop(k, None)
    return eps, {'compactions': compactions, 'model_changes': model_changes, 'session_id': sid}

def to_episode(e, agent, repo, transcript_path):
    """internal record -> api Episode (all detail levels; the API layer drops levels that were not requested)."""
    reply = e['final_text'] or ''
    model = e['models'].most_common(1)[0][0] if e['models'] else e['model_at_start']
    return mask_deep({                         # same masking as the decision store (agentmem/mask.py)
        'episode_id': e['episode_id'], 'session_id': e['session_id'],
        'project': {'path': e['cwd'].most_common(1)[0][0] if e['cwd'] else None, 'repo_id': repo},
        'time': {'start': e['ts'][0], 'end': e['ts'][1]},
        'turns': {'user': e['user_msgs'], 'assistant': len(e['assistant_ids']), 'tool_calls': len(e['L3']),
                  'interrupts': e['interrupts'], 'msg_seq_range': e['seq']},
        'category': None,
        'messages': {
            'L1': {'request': e['prompt'], 'request_truncated': False,
                   'final_reply': reply[-REPLY_TAIL:], 'final_reply_truncated': len(reply) > REPLY_TAIL,
                   'steering': e['steering'], 'summary': None, 'decisions': []},
            'L2': e['L2'],
            'L3': {'total': len(e['L3']), 'offset': 0, 'items': e['L3']}},
        'modifications': e['mods'],
        'source': {'agent': agent, 'model': model, 'transcript_path': transcript_path, 'compactions': e['compactions']}})

def build(raw_path, repo=None, with_session=False):
    lines = []
    for l in open(raw_path, encoding='utf-8', errors='replace'):
        if not l.strip(): continue
        try: lines.append(json.loads(l))
        except Exception: continue
    agent = detect_format(raw_path)
    sid = next((d.get('sessionId') for d in lines if d.get('sessionId')), os.path.splitext(os.path.basename(raw_path))[0])
    if agent == 'codex':
        sid = os.path.splitext(os.path.basename(raw_path))[0][-36:]
        eps, meta = build_codex(lines, sid); sid = meta.pop('session_id')
    elif agent in ('omp', 'pi'):
        sid = os.path.splitext(os.path.basename(raw_path))[0].split('_', 1)[-1]
        eps, meta = build_omp(pi_to_omp(lines) if agent == 'pi' else lines, sid); sid = meta.pop('session_id')
    else:
        eps, meta = build_claude_code(lines, sid)
    out = [to_episode(e, agent, repo, raw_path) for e in eps]
    if not with_session: return out
    ts = [d.get('timestamp') for d in lines if d.get('timestamp')]
    session = {'session_id': sid, 'agent': agent, 'repo_id': repo, 'transcript_path': raw_path,
               'time': {'start': min(ts) if ts else None, 'end': max(ts) if ts else None}, 'episodes': len(out), **meta}
    return {'session': session, 'episodes': out}

L1PROMPT = """각 에피소드(사용자 요청 1개와 에이전트 작업)를 요약하고 카테고리를 하나 고르라. JSON만 출력.
카테고리(코드만): {cats}
summary: 한국어 2~3문장. 무엇을 요청했고, 무엇을 바꿨고, 결과가 어땠는지. **각 요약에는 그 에피소드 블록(## ID 아래)의 내용만 쓴다.** 다른 에피소드에서 알게 된 결과(이후 사용자 피드백 등)를 섞지 마라. 원문에 없는 내용 금지.
출력: {{"items":[{{"id":"..","category":"..","summary":".."}}]}}

{items}
"""

def add_l1(eps, batch=12):
    """L1 summary + category (LLM). Batched per `batch` episodes; a failed batch leaves its episodes unsummarized."""
    from .llm import llm
    for i in range(0, len(eps), batch):
        part = eps[i:i + batch]; items = []
        for e in part:
            mods = e['modifications']
            files = sorted({m['file'] for m in mods if m.get('file') and m['kind'] in ('edit', 'write')})
            plans = sorted({m['file'] for m in mods if m.get('file') and m['kind'] == 'plan_edit'})
            checks = [f"{m['command'][:60]}→{m['outcome']}" for m in mods if m['kind'] == 'check']
            L1 = e['messages']['L1']
            items.append(f"## {e['episode_id']}\n요청: {L1['request'][:1500]}\n수정한 코드 파일: {', '.join(os.path.basename(f) for f in files) or '없음'}\n"
                         f"계획 문서만 수정(코드 아님): {', '.join(os.path.basename(f) for f in plans) or '없음'}\n"
                         f"검사: {'; '.join(checks[-5:]) or '없음'}\n마지막 응답: {L1['final_reply'][-1200:]}")
        try: res, _ = llm(L1PROMPT.format(cats=', '.join(CATEGORIES), items='\n\n'.join(items)), 'episode_l1', keys={'items': [dict]})
        except Exception as ex: print('L1 batch failed:', ex, file=sys.stderr); continue
        by = {it.get('id'): it for it in res.get('items', [])}
        for e in part:
            r = by.get(e['episode_id'], {})
            cat = r.get('category') if r.get('category') in CATEGORIES else None
            e['category'] = {'code': cat, 'label': CATEGORIES.get(cat), 'source': 'llm'} if cat else None
            e['messages']['L1']['summary'] = r.get('summary')
    return eps

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('raw'); ap.add_argument('--repo'); ap.add_argument('--llm', action='store_true')
    ap.add_argument('--with-session', action='store_true')
    a = ap.parse_args()
    out = build(a.raw, a.repo, with_session=a.with_session)
    eps = out['episodes'] if a.with_session else out
    if a.llm: add_l1(eps)
    print(json.dumps(out, ensure_ascii=False, indent=1))
