"""LLM calls for every pipeline step (JSON in the reply is parsed and returned).

backends
  cli  `claude -p` (Claude Code subscription). ALWAYS run with tools off: transcripts contain instructions written for
       other agents, and a tool-enabled call can act on them (clone repos, start containers, read ~/.ssh). Flags:
       --tools "" --strict-mcp-config --no-session-persistence (the last one stops every call from saving a transcript).
  api  Anthropic Messages API through the official SDK (pip install "agentmem[api]"). No tools are ever sent.
       keys, tried in order:  [llm] api_keys_file (one key per line, '#' comments)  ->  $ANTHROPIC_API_KEY
                              ->  macOS Keychain item "anthropic-api-key"  ->  the SDK's own resolution (`ant auth login`)
       A key that is rejected (401/403) or out of credit / usage limit is set aside and the next key is used; when every
       key is set aside the call fails with LLMError. 429 / 5xx / connection errors are retried by the SDK (max_retries)
       and then by llm(). A refusal or a 400 for any other reason is not retried.
       force_model: every step uses this model (e.g. a server that must stay on Haiku). effort: output_config.effort.
       Spend: SPENT (this process, capped by budget) and a ledger file (all runs, capped by api_cap).

configure() is called once by the CLI / server from agentmem.toml; environment variables override it:
  AGENTMEM_BACKEND (cli|api), AGENTMEM_BUDGET_USD (per process), AGENTMEM_API_CAP_USD (all runs, api backend),
  AGENTMEM_API_KEYS_FILE, AGENTMEM_FORCE_MODEL, AGENTMEM_LIMIT_WAIT_HOURS (how long to wait out a CLI usage limit).
"""
import datetime, json, os, re, signal, subprocess, threading, time

class LLMError(RuntimeError): pass
class BudgetExceeded(RuntimeError): pass

# $/MTok (input, output); Haiku 5.5 bills prompts above 100K tokens at the second pair
PRICE = {'claude-haiku-5-5': (0.10, 0.50), 'claude-sonnet-5-5': (2.0, 10.0), 'claude-opus-5-5': (4.0, 20.0), 'claude-fable-5-2': (8.0, 40.0)}
PRICE_LONG = {'claude-haiku-5-5': (100_000, 0.50, 2.50)}
CFG = {'backend': 'cli', 'model': 'claude-haiku-5-5', 'judge_model': 'claude-sonnet-5-5', 'budget': 10.0, 'api_cap': 30.0,
       'data_dir': '.', 'limit_wait_hours': 5.5, 'api_keys_file': None, 'force_model': None, 'effort': None,
       'max_tokens': 16000, 'timeout': 600, 'max_retries': 4, 'ledger': None}
SPENT = [0.0]
_LOCK = threading.Lock()
_LIMIT_DEADLINE = [None]
_KEYS = {'list': None, 'dead': set(), 'clients': {}}

def configure(**kw):
    CFG.update({k: v for k, v in kw.items() if v is not None})
    env = {'backend': 'AGENTMEM_BACKEND', 'budget': 'AGENTMEM_BUDGET_USD', 'api_cap': 'AGENTMEM_API_CAP_USD',
           'limit_wait_hours': 'AGENTMEM_LIMIT_WAIT_HOURS', 'api_keys_file': 'AGENTMEM_API_KEYS_FILE', 'force_model': 'AGENTMEM_FORCE_MODEL'}
    for k, e in env.items():
        if os.environ.get(e): CFG[k] = os.environ[e] if k in ('backend', 'api_keys_file', 'force_model') else float(os.environ[e])
    if CFG['backend'] not in ('cli', 'api'): raise ValueError('llm backend must be cli or api')
    _KEYS.update(list=None, dead=set(), clients={})

def _log(rec):
    os.makedirs(CFG['data_dir'], exist_ok=True)
    with _LOCK, open(os.path.join(CFG['data_dir'], 'llm_calls.jsonl'), 'a') as f: f.write(json.dumps(rec, ensure_ascii=False) + '\n')

def _run(cmd, prompt, timeout):
    """own process group; on timeout kill the whole group (CLI children can keep the pipes open and hang the call)."""
    os.makedirs(CFG['data_dir'], exist_ok=True)             # the CLI runs inside the data dir (first run: not there yet)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         cwd=CFG['data_dir'], start_new_session=True)
    try:
        out, err = p.communicate(prompt, timeout=timeout)
        return subprocess.CompletedProcess(cmd, p.returncode, out, err)
    except subprocess.TimeoutExpired:
        try: os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        try: p.communicate(timeout=10)
        except Exception: pass
        return subprocess.CompletedProcess(cmd, -9, '', f'timeout after {timeout}s')

CLI_FLAGS = ['--output-format', 'json', '--tools', '', '--strict-mcp-config', '--no-session-persistence', '--permission-mode', 'default']

def _cli(prompt, model, timeout):
    r = _run(['claude', '-p', '--model', model, *CLI_FLAGS], prompt, timeout)
    try: out = json.loads(r.stdout)
    except json.JSONDecodeError: out = {'result': r.stdout[:300], 'is_error': True}
    cost = out.get('total_cost_usd') or 0
    failed = bool(out.get('is_error')) or r.returncode != 0 or cost == 0
    return out.get('result', '') or '', cost, out.get('duration_ms'), (((out.get('result') or '')[:200] + ' | ' + r.stderr[:200]) if failed else None)

# ---------------------------------------------------------------- api backend
def _keys():
    """[(label, key or None)] in the order they are tried; None = let the SDK resolve credentials itself."""
    if _KEYS['list'] is not None: return _KEYS['list']
    out = []
    f = CFG['api_keys_file']
    if f:
        f = os.path.expanduser(f)
        if not os.path.exists(f): raise LLMError(f'api_keys_file not found: {f}')
        lines = [l.strip() for l in open(f) if l.strip() and not l.strip().startswith('#')]
        out += [(f'file:{i + 1}', k) for i, k in enumerate(lines)]
    if os.environ.get('ANTHROPIC_API_KEY'): out.append(('env', os.environ['ANTHROPIC_API_KEY']))
    if os.path.exists('/usr/bin/security'):
        r = subprocess.run(['security', 'find-generic-password', '-a', os.environ.get('USER', ''), '-s', 'anthropic-api-key', '-w'],
                           capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip(): out.append(('keychain', r.stdout.strip()))
    if not out: out.append(('sdk-default', None))          # ANTHROPIC_AUTH_TOKEN, `ant auth login` profile, ...
    seen, uniq = set(), []
    for lab, k in out:
        if k not in seen: seen.add(k); uniq.append((lab, k))
    _KEYS['list'] = uniq
    return uniq

def _client(label, key):
    import anthropic
    if label not in _KEYS['clients']:
        kw = {'api_key': key} if key else {}
        _KEYS['clients'][label] = anthropic.Anthropic(max_retries=int(CFG['max_retries']), timeout=float(CFG['timeout']), **kw)
    return _KEYS['clients'][label]

_EXHAUSTED = re.compile(r'credit balance|usage limit|spend limit|billing|quota', re.I)

def _ledger(): return CFG['ledger'] or os.path.join(CFG['data_dir'], 'api_ledger.jsonl')
def api_spent():
    p = _ledger()
    return sum(json.loads(l)['cost'] for l in open(p) if l.strip()) if os.path.exists(p) else 0.0

def cost_of(model, usage):
    pi, po = PRICE.get(model, PRICE['claude-sonnet-5-5'])
    cw = getattr(usage, 'cache_creation_input_tokens', 0) or 0; cr = getattr(usage, 'cache_read_input_tokens', 0) or 0
    prompt = (usage.input_tokens or 0) + cw + cr
    if model in PRICE_LONG and prompt > PRICE_LONG[model][0]: _, pi, po = PRICE_LONG[model]
    return ((usage.input_tokens or 0) * pi + 1.25 * cw * pi + 0.1 * cr * pi + (usage.output_tokens or 0) * po) / 1e6

class _Fatal(Exception): pass          # not worth retrying (refusal, bad request)

_INFLIGHT = [0.0]                      # estimated cost of API calls sent but not yet in the ledger

def estimate(prompt, model):
    """upper bound of one call's cost, reserved against api_cap while the call runs: ~2 chars per token (Korean runs
    denser than English) and a reply as long as max_tokens allows, at the long-prompt price when it could apply"""
    pi, po = PRICE.get(model, PRICE['claude-sonnet-5-5'])
    tin = len(prompt) / 2
    if model in PRICE_LONG and tin > PRICE_LONG[model][0]: _, pi, po = PRICE_LONG[model]
    return (tin * pi + int(CFG['max_tokens']) * po) / 1e6

def _api(prompt, model, timeout):
    est = estimate(prompt, model)
    with _LOCK:                       # concurrent calls cannot all pass the cap check before any of them is recorded
        spent = api_spent()
        if spent + _INFLIGHT[0] + est > CFG['api_cap']:
            raise BudgetExceeded(f'API total ${spent:.2f} (+${_INFLIGHT[0]:.2f} in flight) + this call ~${est:.2f} > cap ${CFG["api_cap"]:.2f} ({_ledger()})')
        _INFLIGHT[0] += est
    try: return _api_call(prompt, model, timeout)
    finally:
        with _LOCK: _INFLIGHT[0] -= est

def _api_call(prompt, model, timeout):
    import anthropic
    kw = {'output_config': {'effort': CFG['effort']}} if CFG['effort'] else {}
    t0 = time.time()
    for label, key in _keys():
        if label in _KEYS['dead']: continue
        try:
            m = _client(label, key).with_options(timeout=timeout).messages.create(
                model=model, max_tokens=int(CFG['max_tokens']), messages=[{'role': 'user', 'content': prompt}], **kw)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            _set_aside(label, f'{type(e).__name__}'); continue
        except anthropic.BadRequestError as e:
            if _EXHAUSTED.search(str(e)): _set_aside(label, 'out of credit / usage limit'); continue
            raise _Fatal(f'BadRequestError: {str(e)[:300]}')
        except anthropic.NotFoundError as e:
            raise _Fatal(f'NotFoundError (model {model}?): {str(e)[:200]}')
        except (anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            return '', 0.0, int(1000 * (time.time() - t0)), f'{type(e).__name__}: {str(e)[:200]}'
        cost = cost_of(model, m.usage)
        os.makedirs(os.path.dirname(_ledger()) or '.', exist_ok=True)
        with _LOCK, open(_ledger(), 'a') as f: f.write(json.dumps({'t': now(), 'model': model, 'cost': cost, 'key': label}) + '\n')
        if m.stop_reason == 'refusal':
            cat = getattr(getattr(m, 'stop_details', None), 'category', None)
            raise _Fatal(f'refusal (category={cat})')
        txt = ''.join(b.text for b in m.content if b.type == 'text')
        err = None if m.stop_reason in ('end_turn', 'stop_sequence') else f'stop_reason={m.stop_reason}'
        return txt, cost or 1e-9, int(1000 * (time.time() - t0)), err
    raise LLMError('every API key is set aside (rejected, out of credit or over its usage limit): ' + ', '.join(sorted(_KEYS['dead'])))

def _set_aside(label, why):
    with _LOCK:
        if label not in _KEYS['dead']:
            _KEYS['dead'].add(label); print(f'[llm] API key {label} set aside: {why}; trying the next key', flush=True)

NULL = type(None)

def shape_error(obj, shape):
    """None when obj matches shape, else what is wrong. shape: {key: spec}; spec is a type / tuple of types, or [item]
    for a list whose items match item (dict, or {key: spec} for objects with those keys). [] / {} are valid values."""
    if not isinstance(obj, dict): return f'top level is {type(obj).__name__}, not an object'
    for k, spec in shape.items():
        if k not in obj: return f'no "{k}"'
        v = obj[k]
        if isinstance(spec, list):
            if not isinstance(v, list): return f'"{k}" is {type(v).__name__}, not a list'
            item = spec[0] if spec else None
            for i, x in enumerate(v):
                if item is dict and not isinstance(x, dict): return f'"{k}"[{i}] is not an object'
                if isinstance(item, dict):
                    err = shape_error(x, item)
                    if err: return f'"{k}"[{i}]: {err}'
        elif not isinstance(v, spec): return f'"{k}" is {type(v).__name__}'
    return None

def llm(prompt, step, timeout=600, retries=4, model=None, text=False, keys=()):
    """-> (parsed JSON object, cost); text=True -> (reply text, cost) for free-form output (handoff documents). Raises LLMError after retries (a failed call never looks like an empty result,
    so watermarks never move past unprocessed messages) and BudgetExceeded once the process budget is used up.
    keys: names that must be at the top level, or a shape for shape_error() (types too). A reply with no JSON object or
    of the wrong shape is a failed attempt (retried, then LLMError), never {}: callers move watermarks only on success."""
    model = CFG['force_model'] or model or CFG['model']; last = ''; attempt = -1
    while attempt + 1 < retries:
        attempt += 1
        if SPENT[0] >= CFG['budget']: raise BudgetExceeded(f'spent ${SPENT[0]:.2f} >= budget ${CFG["budget"]:.2f} at {step}')
        try: txt, cost, ms, err = (_api if CFG['backend'] == 'api' else _cli)(prompt, model, timeout)
        except _Fatal as e:
            _log({'t': now(), 'step': step, 'model': model, 'cost': 0, 'len': len(prompt), 'attempt': attempt, 'error': str(e)})
            raise LLMError(f'{step}: {e}')
        with _LOCK: SPENT[0] += cost or 0
        _log({'t': now(), 'step': step, 'model': model, 'cost': cost, 'ms': ms, 'len': len(prompt), 'attempt': attempt, 'error': err})
        if err and re.search(r'hit your .*limit', err):          # CLI usage limit: wait for the reset instead of burning retries
            if _LIMIT_DEADLINE[0] is None: _LIMIT_DEADLINE[0] = time.time() + CFG['limit_wait_hours'] * 3600
            if time.time() < _LIMIT_DEADLINE[0]:
                print(f'[llm] usage limit, waiting 15 min: {err[:80]}', flush=True); time.sleep(900); attempt -= 1; continue
        if err: last = err; time.sleep(20 * (attempt + 1)); continue
        if text:
            if txt.strip(): return txt.strip(), cost
            last = 'empty reply'; continue
        m = re.search(r'\{[\s\S]*\}', txt)
        if not m: last = 'no JSON object in reply: ' + txt[:200]; continue
        try: obj = json.loads(m.group(0))
        except json.JSONDecodeError: last = 'unparseable JSON: ' + txt[:200]; continue
        err = shape_error(obj, keys if isinstance(keys, dict) else {k: object for k in keys})
        if err: last = f'reply of the wrong shape ({err}): ' + txt[:200]; continue
        return obj, cost
    raise LLMError(f'{step}: {last}')

def norm(s): return re.sub(r'\s+', ' ', s or '').strip()
def parse(t): return datetime.datetime.fromisoformat(t.replace('Z', '+00:00'))
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')
