/**
 * agentmem-update: keep the agentmem store current from pi sessions (docs/PI.md).
 *
 *   prompt finished (agent_end) ─▶ wait AGENTMEM_IDLE_S without a new prompt ─▶ `agentmem update --if-idle` (background)
 *   pi exits / switches session (session_shutdown) ─▶ the same, right away
 *
 * The update runs detached, so pi never waits for it and it finishes even after pi exits. agentmem lets only one update
 * run per data dir; a call that arrives while one runs leaves a note and the running update does one more pass.
 * Output goes to update.log next to the config file.
 *
 * Install: `agentmem init --agent pi --extension` copies it to ~/.pi/agent/extensions/ (or copy it to <project>/.pi/extensions/).
 *
 * Environment:
 *   AGENTMEM_BIN       agentmem command (default "agentmem")
 *   AGENTMEM_CONFIG    config file (default ~/.agentmem/agentmem.toml, written by `agentmem init --agent pi`)
 *   AGENTMEM_IDLE_S    seconds without a new prompt before updating (default 300; 0 = after every prompt)
 *   AGENTMEM_AUTO      "0" turns automatic updates off (the /memory command still works)
 */

import { spawn } from "node:child_process";
import { closeSync, mkdirSync, openSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import type { ExtensionAPI, ExtensionCommandContext } from "@mariozechner/pi-coding-agent";

const env = process.env;
const bin = env.AGENTMEM_BIN ?? "agentmem";
const config = env.AGENTMEM_CONFIG ?? join(homedir(), ".agentmem", "agentmem.toml");
const idleMs = Math.max(0, Number(env.AGENTMEM_IDLE_S ?? "300")) * 1000;
const auto = env.AGENTMEM_AUTO !== "0";
const logFile = join(dirname(config), "update.log");

/** start `agentmem update --if-idle` detached; output appended to update.log */
function startUpdate(): boolean {
	try {
		mkdirSync(dirname(logFile), { recursive: true });
		const fd = openSync(logFile, "a");
		const child = spawn(bin, ["-c", config, "update", "--if-idle"], { detached: true, stdio: ["ignore", fd, fd] });
		child.on("error", () => {}); // agentmem not installed: nothing to do here, /memory status shows it
		child.unref();
		closeSync(fd);
		return true;
	} catch {
		return false;
	}
}

export default function agentmemUpdate(pi: ExtensionAPI) {
	let timer: ReturnType<typeof setTimeout> | undefined;
	let dirty = false; // a prompt finished since the last update started

	const fire = () => {
		if (timer) clearTimeout(timer);
		timer = undefined;
		if (!dirty) return;
		dirty = false;
		startUpdate();
	};

	pi.on("input", async () => {
		// a new prompt: the conversation is still going, push the update back
		if (timer) clearTimeout(timer);
		timer = undefined;
	});

	pi.on("agent_end", async () => {
		if (!auto) return;
		dirty = true;
		if (timer) clearTimeout(timer);
		timer = setTimeout(fire, idleMs);
		timer.unref?.();
	});

	pi.on("session_shutdown", async () => {
		if (auto) fire();
	});

	pi.registerCommand("memory", {
		description: "agentmem: /memory update (update the store now) | /memory status",
		handler: async (args: string, ctx: ExtensionCommandContext) => {
			const sub = (args ?? "").trim() || "status";
			if (sub === "update") {
				dirty = false;
				if (timer) clearTimeout(timer);
				timer = undefined;
				ctx.ui.notify(startUpdate() ? `agentmem update started (log: ${logFile})` : `could not start ${bin}`, "info");
				return;
			}
			if (sub === "status") {
				const r = await pi.exec(bin, ["-c", config, "status"], { timeout: 30000 });
				if (r.code !== 0) {
					ctx.ui.notify(`${bin} status failed (${r.code}): ${(r.stderr || r.stdout).slice(0, 400)}`, "error");
					return;
				}
				try {
					const s = JSON.parse(r.stdout) as { sessions?: number; projects?: Record<string, { decisions?: { active?: number } }> };
					const lines = Object.entries(s.projects ?? {}).map(
						([name, p]) => `  ${name}: ${p.decisions?.active ?? 0} active decisions`,
					);
					ctx.ui.notify([`agentmem: ${s.sessions ?? 0} sessions`, ...lines, `auto update: ${auto ? `on (${idleMs / 1000}s idle)` : "off"}`].join("\n"), "info");
				} catch {
					ctx.ui.notify(r.stdout.slice(0, 800), "info");
				}
				return;
			}
			ctx.ui.notify(`unknown subcommand: ${sub} (update | status)`, "warning");
		},
	});
}
