"""First build and automatic updates.

  agentmem init --agent pi [--build] [--extension]
                                       config for pi sessions (~/.pi/agent/sessions): one [[projects]] entry per repository
                                       found in the sessions' working directories; --build runs the first update right away;
                                       --extension installs the pi extension (agentmem/integrations/agentmem-update.ts)
  agentmem update --if-idle            what the pi extension runs after a prompt / on exit: when another
                                       update is running, leave a note and return; the running one does one more pass
  agentmem watch [--interval S]        update whenever transcripts change (no hook needed; foreground loop)

Only one update runs per data dir (lock file <data>/.update.lock).
"""
import fcntl, glob, json, os, sys, time

def toml_str(s):
    """TOML basic string. json.dumps would write non-BMP characters (emoji) as surrogate pairs (\\ud83d...), which TOML
    rejects; keep them as they are and escape only what TOML forbids raw (C0 controls, DEL, quote, backslash)."""
    out = []
    for ch in s:
        o = ord(ch)
        if ch == '"': out.append('\\"')
        elif ch == '\\': out.append('\\\\')
        elif o < 0x20 or o == 0x7f: out.append({'\n': '\\n', '\t': '\\t', '\r': '\\r'}.get(ch, f'\\u{o:04X}'))
        else: out.append(ch)
    return '"' + ''.join(out) + '"'
from contextlib import contextmanager

PI_SESSIONS = '~/.pi/agent/sessions'
HOME_CONFIG = '~/.agentmem/agentmem.toml'

# ---------------------------------------------------------------- one update at a time
class Busy(Exception): pass

@contextmanager
def lock(cfg):
    path = cfg.root('.update.lock'); os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = open(path, 'a+')
    try:
        try: fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise Busy(path)
        fh.seek(0); fh.truncate(); fh.write(f'{os.getpid()} {time.strftime("%Y-%m-%dT%H:%M:%S")}\n'); fh.flush()
        yield
    finally:
        try: fcntl.flock(fh, fcntl.LOCK_UN)
        finally: fh.close()

# the note a busy request leaves: {"stages": null (every stage) | [names], "at": ...}; requests merge into one note
def _merge(a, b):
    """stages that cover both requests (None = every stage)"""
    return None if a is None or b is None else sorted(set(a) | set(b))

@contextmanager
def _note_lock(cfg):
    os.makedirs(cfg.root(), exist_ok=True); fh = open(cfg.root('.update.pending.lock'), 'a+')
    try: fcntl.flock(fh, fcntl.LOCK_EX); yield
    finally: fcntl.flock(fh, fcntl.LOCK_UN); fh.close()

def _leave_note(cfg, stages):
    with _note_lock(cfg):
        p = cfg.root('.update.pending'); prev = _read(p)
        merged = stages if prev is False else _merge(prev, stages)
        tmp = p + '.tmp'; json.dump({'stages': merged, 'at': time.strftime('%Y-%m-%dT%H:%M:%S')}, open(tmp, 'w')); os.replace(tmp, p)

def _take_note(cfg):
    """-> stages the note asks for (None = all), or False when there is no note"""
    with _note_lock(cfg):
        p = cfg.root('.update.pending'); got = _read(p)
        if got is not False: os.remove(p)
        return got

def _read(p):
    if not os.path.exists(p): return False
    try: return json.load(open(p)).get('stages')
    except Exception: return None                      # unreadable / old plain-text note: run everything

def run(cfg, stages=None, if_idle=False, log=print, max_passes=20):
    """update under the lock -> list of (step, report) per pass, or None when another process took the request.

    if_idle: when busy, leave a note (<data>/.update.pending, with the stages asked for), then try the lock once more.
    A request is never lost and never shrunk:
      * the holder takes the note before each pass and, after releasing the lock, looks for it again; a note found
        then means a request arrived after its last check, so it takes the lock again (or leaves it to whoever has it)
      * the requester tries the lock after writing the note, so a holder that already finished is replaced by it
      * a pass run for a note covers the note's stages and the holder's own (None = every stage)
      * a pass that fails puts the note back, so the next update (or the next hook call) does that request"""
    from . import pipeline as P
    os.makedirs(cfg.root(), exist_ok=True)
    out, noted = [], False
    while len(out) < max_passes:
        try:
            with lock(cfg):
                while len(out) < max_passes:
                    note = _take_note(cfg)
                    run_stages = stages if note is False else _merge(stages, note)
                    try: out.append(P.update(cfg, run_stages, log))
                    except BaseException:
                        if note is not False: _leave_note(cfg, note)      # the request it served is not done: keep it
                        raise
                    if not os.path.exists(cfg.root('.update.pending')): break
                    log('changes arrived during the update: one more pass')
        except Busy:
            if out: return out                         # another process took the lock after ours: the note is its job
            if not if_idle: raise
            if noted:
                log('another update is running; it will pick these changes up'); return None
            _leave_note(cfg, stages); noted = True
            continue                                   # the holder may have just finished: try once more
        if not os.path.exists(cfg.root('.update.pending')): return out
        log('a request arrived as the update finished: one more pass')
    return out

def watch(cfg, interval=300, stages=None, log=print):
    """poll the sources every `interval` seconds; update when a transcript is new or changed"""
    from . import transcripts as T
    seen = None
    while True:
        sig = {f: (st.st_size, st.st_mtime_ns) for f in T.find(cfg) for st in [os.stat(f)]}
        if sig != seen:
            try:
                if run(cfg, stages, if_idle=True, log=log) is not None: seen = sig
            except Exception as e:                      # keep watching; the next change retries
                log(f'update failed: {type(e).__name__}: {e}')
        time.sleep(interval)

# ---------------------------------------------------------------- pi setup
def repo_root(cwd):
    """the git repository holding cwd (its top folder), else cwd itself"""
    d = cwd
    while d and d != os.path.dirname(d):
        if os.path.exists(os.path.join(d, '.git')): return d
        d = os.path.dirname(d)
    return cwd

def pi_projects(sessions_dir):
    """[(name, root, n_sessions)] from the working directories of the pi sessions (session header cwd)"""
    from . import transcripts as T
    roots = {}
    for f in sorted(glob.glob(os.path.join(sessions_dir, '**', '*.jsonl'), recursive=True)):
        try: cwd = T.read(f)['cwd']
        except Exception: continue
        if cwd: r = repo_root(cwd.rstrip('/')); roots[r] = roots.get(r, 0) + 1
    out, used = [], set()
    for r in sorted(roots, key=lambda r: -roots[r]):
        name = os.path.basename(r) or 'root'
        if name in used: name = f'{os.path.basename(os.path.dirname(r))}__{name}'
        used.add(name); out.append((name, r, roots[r]))
    return out

def pi_config(sessions_dir=PI_SESSIONS, data_dir='data'):
    """agentmem.toml text for pi: the sessions folder as the source, one project per repository found"""
    from .cli import TEMPLATE
    sd = os.path.expanduser(sessions_dir)
    projects = pi_projects(sd) if os.path.isdir(sd) else []
    block = ''.join(f'[[projects]]                       # {n} pi sessions\nname = {toml_str(name)}\nmatch = [{toml_str(root)}]\n\n'
                    for name, root, n in projects)
    src = (f'[[sources]]                        # pi (badlogic/pi-mono): only the active branch of each session is read\n'
           f'path = {toml_str(sessions_dir)}\nglob = "**/*.jsonl"\n\n')
    text = TEMPLATE.replace('dir = "data"', f'dir = {toml_str(data_dir)}', 1)
    head, rest = text.split('\n[scope]', 1)
    return head.rstrip() + '\n\n' + src + block + '[scope]' + rest, projects

def pi_init(path, build=False, yes=False, log=print):
    if os.path.exists(path): sys.exit(f'{path} exists; not overwritten')
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    text, projects = pi_config(data_dir='data')
    open(path, 'w').write(text)
    log(f'wrote {path}: source {PI_SESSIONS}, {len(projects)} projects'
        + ''.join(f'\n  {name:<24} {root}  ({n} sessions)' for name, root, n in projects)
        + ('' if projects else f'\n  (no pi sessions in {PI_SESSIONS} yet: unmatched sessions get their folder name)'))
    return text

PI_EXTENSIONS = '~/.pi/agent/extensions'
def install_extension(log=print):
    """copy the pi extension that runs `agentmem update --if-idle` (agent_end + idle, session_shutdown) into pi"""
    import shutil
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'integrations', 'agentmem-update.ts')
    dst_dir = os.path.expanduser(PI_EXTENSIONS); os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, 'agentmem-update.ts'); shutil.copy(src, dst)
    exe = shutil.which('agentmem')
    log(f'installed {dst} (restart pi). It runs `{exe or "agentmem"} update --if-idle`'
        + ('' if exe else '; agentmem is not on PATH here: set AGENTMEM_BIN for pi'))
    return dst
