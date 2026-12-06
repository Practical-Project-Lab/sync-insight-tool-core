"""agentmem command line.

  agentmem init                      write agentmem.toml (edit sources / projects before the first update)
  agentmem init --agent pi [--build] [--yes] [--extension]
                                     config for pi sessions with one project per repository found; --build: first update now;
                                     --extension: install the pi extension that keeps the store updated (docs/PI.md)
  agentmem update [--plan] [--only STAGES] [--yes] [--if-idle]
                                     one lifecycle run over new / changed transcripts (--plan: count only, no LLM;
                                     --if-idle: when another update is running, let it take these changes and return)
  agentmem watch [--interval S]      update whenever transcripts change (foreground loop)
  agentmem status                    store sizes per project, last run
  agentmem split                     move a single-folder store (data/decisions.db ...) into one folder per project
  agentmem llm-check                 one tiny call through the configured backend (keys, model, cost)
  agentmem ask "question" [--scope NAME] [--purpose TEXT] [--json]
  agentmem doc "feature" [--purpose TEXT] [--scope NAME] [--files F ...] [--episodes ID ...] [--json]
               [--generate [--cond IR|I0] [--out doc.md]]
                                     handoff document (team template T3): material pack, or the written document
  agentmem serve [--host H] [--port P] [--no-llm] [--no-dense] [--no-log]      REST API + POST /mcp
  agentmem mcp [--no-llm] [--no-dense] [--no-log]                              MCP server on stdio (for agent plugins)
global: -c / --config PATH (default $AGENTMEM_CONFIG, else ./agentmem.toml, else ~/.agentmem/agentmem.toml)
"""
import argparse, json, os, sys
from . import config as C

TEMPLATE = '''# agentmem configuration. Paths are relative to this file.

[data]
dir = "data"                       # data root
layout = "per_project"             # one folder per project: data/<project>/{decisions.db, episodes.db, dense.pt};
                                   # "single" = everything in data/ (decisions of all projects compared together)

# Transcript folders. Claude Code keeps one folder per working directory under ~/.claude/projects;
# Codex keeps rollouts under ~/.codex/sessions (glob "**/rollout-*.jsonl"); omp keeps sessions under ~/.omp/agent/sessions, pi under ~/.pi/agent/sessions. Add one [[sources]] per folder you want to index.
# [[sources]]
# path = "~/.claude/projects/-Users-me-work-myapp"
# glob = "*.jsonl"
# exclude = []                     # fnmatch patterns; */subagents/* is always excluded

# Projects (decision scope). A session belongs to the first project whose `match` is a prefix of its working directory
# (absolute path) or a substring of it (anything else). The description is used when scope.fallback = "llm".
# [[projects]]
# name = "myapp"
# description = "FastAPI + React data quality service"
# match = ["~/work/myapp"]

[scope]
fallback = "cwd"                   # unmatched sessions: "cwd" (folder name) | "llm" (vote among projects) | "unknown"

[llm]
backend = "cli"                    # "cli" = claude -p (subscription; tools always disabled) | "api" = Anthropic API (pip install "agentmem[api]")
model = "claude-haiku-5-5"         # extraction, judging, answering
judge_model = "claude-sonnet-5-5"  # evaluation only
budget_usd = 10.0                  # stop a run after this much (per process)
api_cap_usd = 30.0                 # api backend: total across all runs (ledger in the data dir)
# api backend only:
# api_keys_file = "/etc/agentmem/anthropic_keys"   # one key per line, tried top to bottom; a key that is rejected or out of
#                                                  # credit is set aside. Then $ANTHROPIC_API_KEY, the macOS Keychain item
#                                                  # "anthropic-api-key", and finally `ant auth login`.
# force_model = "claude-haiku-5-5"                 # every step uses this model
# effort = "low"                                   # output_config.effort (model default when unset)
# max_retries = 4                                  # SDK retries for 429 / 5xx / connection errors
# timeout_s = 600

[episodes]
summaries = true                   # L1 summary + category per episode (LLM, batched)

[dense]
enabled = "auto"                   # true | false | "auto" (on when torch + sentence-transformers are installed)
models_dir = "models"              # bge-m3 and bge-reranker-v2-m3 (scripts/fetch_models.sh), else downloaded from Hugging Face

[server]
host = "127.0.0.1"                 # keep it local: episodes contain raw tool inputs and outputs
port = 8765
log = true                         # data/query_log.jsonl: one line per /v1/search and /v1/answer call
'''

def main(argv=None):
    ap = argparse.ArgumentParser(prog='agentmem', description='Decision memory over coding-agent transcripts')
    ap.add_argument('-c', '--config', default=None)
    sub = ap.add_subparsers(dest='cmd', required=True)
    i = sub.add_parser('init'); i.add_argument('--agent', choices=('pi',)); i.add_argument('--build', action='store_true')
    i.add_argument('--yes', '-y', action='store_true'); i.add_argument('--extension', action='store_true')
    u = sub.add_parser('update'); u.add_argument('--plan', action='store_true'); u.add_argument('--only'); u.add_argument('--yes', '-y', action='store_true')
    u.add_argument('--if-idle', action='store_true')
    w = sub.add_parser('watch'); w.add_argument('--interval', type=float, default=300); w.add_argument('--only')
    sub.add_parser('status'); sub.add_parser('llm-check'); sub.add_parser('split')
    k = sub.add_parser('ask'); k.add_argument('question'); k.add_argument('--scope'); k.add_argument('--purpose'); k.add_argument('--k', type=int, default=5)
    k.add_argument('--json', action='store_true'); k.add_argument('--no-dense', action='store_true')
    d = sub.add_parser('doc'); d.add_argument('feature'); d.add_argument('--purpose', default=''); d.add_argument('--scope')
    d.add_argument('--files', nargs='*', default=[]); d.add_argument('--episodes', nargs='*'); d.add_argument('--max-items', type=int, default=2)
    d.add_argument('--json', action='store_true'); d.add_argument('--generate', action='store_true')
    d.add_argument('--cond', default='IR', choices=('IR', 'I0')); d.add_argument('--out'); d.add_argument('--no-dense', action='store_true')
    s = sub.add_parser('serve'); s.add_argument('--host'); s.add_argument('--port', type=int)
    for f in ('--no-llm', '--no-dense', '--no-log'): s.add_argument(f, action='store_true')
    m = sub.add_parser('mcp')
    for f in ('--no-llm', '--no-dense', '--no-log'): m.add_argument(f, action='store_true')
    a = ap.parse_args(argv)

    if a.config is None:                               # $AGENTMEM_CONFIG, ./agentmem.toml, ~/.agentmem/agentmem.toml (pi setup)
        home = os.path.expanduser('~/.agentmem/agentmem.toml')
        if os.environ.get('AGENTMEM_CONFIG'): a.config = os.environ['AGENTMEM_CONFIG']
        elif a.cmd == 'init': a.config = home if a.agent == 'pi' else 'agentmem.toml'
        else: a.config = 'agentmem.toml' if os.path.exists('agentmem.toml') or not os.path.exists(home) else home
    if a.cmd == 'init':
        if a.agent == 'pi':
            from . import autoupdate as AU
            AU.pi_init(a.config)
            if a.extension: AU.install_extension()
            else: print('automatic updates while using pi: agentmem init --agent pi --extension, or copy '
                        f'{os.path.join(os.path.dirname(AU.__file__), "integrations", "agentmem-update.ts")} to ~/.pi/agent/extensions/')
            if not a.build: print(f'next: agentmem -c {a.config} update --plan, then agentmem -c {a.config} update'); return
            a.cmd, a.plan, a.only, a.if_idle = 'update', False, None, False      # first build right away
        else:
            if os.path.exists(a.config): sys.exit(f'{a.config} exists; not overwritten')
            open(a.config, 'w').write(TEMPLATE); print(f'wrote {a.config}: add [[sources]] and [[projects]], then `agentmem update --plan`'); return

    cfg = C.load(a.config); C.setup_llm(cfg)
    if a.cmd == 'llm-check':
        from . import llm as L
        t = __import__('time').time()
        try: out, cost = L.llm('JSON만 출력: {"ok": true}', 'llm_check', timeout=60, retries=2)
        except Exception as e: sys.exit(f'FAIL {type(e).__name__}: {e}')
        info = {'backend': L.CFG['backend'], 'model': L.CFG['force_model'] or L.CFG['model'], 'reply': out, 'cost_usd': round(cost, 6),
                'secs': round(__import__('time').time() - t, 1)}
        if L.CFG['backend'] == 'api':
            info.update(keys=[lab for lab, _ in L._keys()], set_aside=sorted(L._KEYS['dead']), ledger_total_usd=round(L.api_spent(), 4),
                        api_cap_usd=L.CFG['api_cap'])
        print(json.dumps(info, ensure_ascii=False, indent=1)); return
    if a.cmd == 'split':
        from .pipeline import split
        if not cfg.per_project: sys.exit('[data] layout = "single": nothing to split (set layout = "per_project" first)')
        print(json.dumps(split(cfg), ensure_ascii=False, indent=1)); return
    if a.cmd == 'status':
        from .pipeline import status
        print(json.dumps(status(cfg), ensure_ascii=False, indent=1)); return

    if a.cmd == 'update':
        from . import pipeline as P
        if not cfg['sources']: sys.exit('no [[sources]] in the config')
        from . import autoupdate as AU
        stages = [x.strip() for x in a.only.split(',')] if a.only else None
        if stages and set(stages) - set(P.STAGES): sys.exit(f'unknown stage; choose from {P.STAGES}')
        if a.plan:                                     # always read-only, whatever else is given
            print(json.dumps(P.plan(cfg), ensure_ascii=False, indent=1)); return
        if a.if_idle:                                  # hooks: no prompt, no plan print, never two updates at once
            out = AU.run(cfg, stages, if_idle=True, log=lambda m: print(m, file=sys.stderr))
            if out: print(json.dumps({'passes': len(out), 'step': out[-1][0], **out[-1][1].get('total', {})}, ensure_ascii=False))
            return
        p = P.plan(cfg); print(json.dumps(p, ensure_ascii=False, indent=1))
        if not a.yes and p['new_or_changed'] and sys.stdin.isatty():
            if input(f'process {p["new_or_changed"]} transcripts (~{p["extract_windows_approx"]} extraction calls + judging) with '
                     f'{cfg["llm"]["backend"]} / {cfg["llm"]["model"]}? [y/N] ').strip().lower() != 'y': return
        try: out = AU.run(cfg, stages)
        except AU.Busy: sys.exit('another agentmem update is running on this data dir (use --if-idle to leave it the changes)')
        step, R = out[-1]
        print(json.dumps({'step': step, **R.get('total', {})}, ensure_ascii=False)); return

    if a.cmd == 'watch':
        from . import autoupdate as AU
        if not cfg['sources']: sys.exit('no [[sources]] in the config')
        print(f'watching {[s["path"] for s in cfg["sources"]]} every {a.interval:g}s (Ctrl-C to stop)', flush=True)
        try: AU.watch(cfg, a.interval, [x.strip() for x in a.only.split(',')] if a.only else None)
        except KeyboardInterrupt: pass
        return

    if a.cmd == 'ask':
        import sqlite3
        from . import answer as Q
        stores = cfg.stores()
        if a.scope in stores: pc = stores[a.scope]
        elif len(stores) == 1: pc = next(iter(stores.values()))
        elif not stores: sys.exit('no decision store yet: run agentmem update')
        else: sys.exit(f'several projects: pass --scope (one of {sorted(stores)})')
        if not os.path.exists(pc.p('decisions.db')): sys.exit('no decision store yet: run agentmem update')
        con = sqlite3.connect(pc.p('decisions.db'))
        D = None if a.no_dense else C.setup_dense(cfg)
        idx = D.Index(pc.p('dense.pt'), 'decisions').sync(D.decision_rows(con), log=lambda m: print(m, file=sys.stderr)) if D else None
        res, hits, q = Q.ask(con, a.question, a.purpose, a.scope, a.k, idx)
        if a.json:
            print(json.dumps({'query': q, 'result': res, 'candidates': Q.candidates_block(con, hits, res)}, ensure_ascii=False, indent=1, default=str)); return
        print(f'질문: {q}\n상태: {res["status"]}')
        if res['answer'] != '모름':
            for d in res['chain']: print('  ' + Q._line(con, d))
            print('  spec §4: ' + Q.why_block(con, res['answer'])['spec_line'])
            c = Q.card(con, res['answer']); print(f'  근거: "{(c["quote"] or "")[:160]}"  (세션 {c["session"][:8]} #{c["msg_seq"]})')
            for x in res.get('alternatives', []): print(f'  다른 답: {Q._line(con, x["answer"])}')
        for x in res.get('partial_candidates', []): print(f'  부분 후보: {Q._line(con, x["id"])}')
        print('후보: ' + ', '.join(f"{c['rank']}.{c['id']}({c.get('outcome')})" for c in Q.candidates_block(con, hits, res)))
        return

    if a.cmd == 'doc':
        from . import server as SV, docpack as DP
        SV.setup(cfg, llm_on=True, dense_on=not a.no_dense, log=False)
        try: _, out = SV.document_pack({'feature': a.feature, 'purpose': a.purpose, 'scope': a.scope, 'files': a.files, 'episode_ids': a.episodes,
                                        'max_items': a.max_items, 'render': True, 'generate': a.generate, 'cond': a.cond, 'caller': 'cli'})
        except SV.ApiError as e: sys.exit(f'{e.code}: {e.msg}')
        if a.json: print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
        elif a.generate: print(out['document'])
        else: print(out['prompt_block'])
        if a.out and a.generate: open(a.out, 'w').write(out['document'] + '\n')
        print(f"[episodes {', '.join(out['pack']['episodes'])}; missing {out['pack']['missing_required']}; ${out['usage']['llm_cost_usd']}]", file=sys.stderr)
        return

    if a.cmd == 'mcp':
        from .mcp import stdio
        stdio(cfg, llm_on=not a.no_llm, dense_on=not a.no_dense, log=not a.no_log); return

    if a.cmd == 'serve':
        from .server import serve
        serve(cfg, a.host, a.port, llm_on=not a.no_llm, dense_on=not a.no_dense, log=not a.no_log)

if __name__ == '__main__':
    main()
