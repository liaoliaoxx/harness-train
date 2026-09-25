import { isAbsolute, relative, resolve } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const MAX_BASH_SECONDS = 120;
const MAX_BASH_OUTPUT_BYTES = 1024 * 1024;
const MAX_CONSECUTIVE_TOOL_ERRORS = 3;
const MAX_AGENT_SECONDS = 600;

function staysInside(root: string, value: string): boolean {
	const resolved = resolve(root, value);
	const rel = relative(root, resolved);
	return rel === "" || (!rel.startsWith("..") && !isAbsolute(rel));
}

function workspaceRelative(root: string, value: string): string {
	const rel = relative(root, resolve(root, value));
	return rel === "" ? "." : rel;
}

function escapeRegExp(value: string): string {
	return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function normalizeWorkspaceCommand(root: string, command: string): string {
	const rootPattern = new RegExp(`${escapeRegExp(root)}(?=/|\\s|$)`, "g");
	const withoutAbsoluteWorkspaceCd = command.replace(
		/^\s*cd\s+(?:"\/[^"]*"|'\/[^']*'|\/[^\s;&|]+)\s*&&\s*/,
		"",
	);
	return withoutAbsoluteWorkspaceCd.replace(rootPattern, ".");
}

function shellQuote(value: string): string {
	return `'${value.replace(/'/g, `'"'"'`)}'`;
}

function boundedWorkspaceCommand(root: string, command: string): string {
	return [
		"set -o pipefail",
		`cd -- ${shellQuote(root)}`,
		`/bin/timeout --signal=TERM --kill-after=5s ${MAX_BASH_SECONDS}s /bin/bash --noprofile --norc -c ${shellQuote(command)} 2>&1 | /bin/head -c ${MAX_BASH_OUTPUT_BYTES}`,
	].join("; ");
}

export default function (pi: ExtensionAPI) {
	const root = resolve(process.cwd());
	let consecutiveToolErrors = 0;
	let agentTimer: NodeJS.Timeout | undefined;
	const clearAgentTimer = () => {
		if (agentTimer) clearTimeout(agentTimer);
		agentTimer = undefined;
	};
	const forbiddenCommand = [
		/(^|[\/\s"'=])\.\.(?=\/|[\\\s"';&|]|$)/,
		/(^|[;&|]\s*)cd\s+\.\.(?:\/|\s|$)/i,
		/(^|\s)(?:curl|wget|nc|ncat|ssh|scp|rsync)\b/i,
		/(^|\s)(?:env|printenv)\b/i,
		/\/proc\//i,
		/\/home\//i,
		/\/media\//i,
		/\/root\//i,
		/\bgolden\.xlsx\b/i,
		/\bevaluator-cases\.json\b/i,
	];

	pi.on("tool_call", async (event) => {
		if (event.toolName === "read" || event.toolName === "write" || event.toolName === "edit") {
			const path = event.input.path;
			if (typeof path !== "string" || !staysInside(root, path)) {
				return { block: true, reason: "File access outside the task workspace is forbidden" };
			}
			if (isAbsolute(path)) {
				event.input.path = workspaceRelative(root, path);
			}
		}

		if (event.toolName === "bash") {
			const command = event.input.command;
			if (typeof command !== "string") {
				return { block: true, reason: "Command violates the benchmark workspace policy" };
			}
			const normalizedCommand = normalizeWorkspaceCommand(root, command);
			if (forbiddenCommand.some((pattern) => pattern.test(normalizedCommand))) {
				return { block: true, reason: "Command violates the benchmark workspace policy" };
			}
			event.input.command = boundedWorkspaceCommand(root, normalizedCommand);
			const requestedTimeout = event.input.timeout;
			event.input.timeout =
				typeof requestedTimeout === "number" && Number.isFinite(requestedTimeout) && requestedTimeout > 0
					? Math.min(requestedTimeout, MAX_BASH_SECONDS + 10)
					: MAX_BASH_SECONDS + 10;
		}

		return undefined;
	});

	pi.on("tool_result", async (event, ctx) => {
		consecutiveToolErrors = event.isError ? consecutiveToolErrors + 1 : 0;
		if (consecutiveToolErrors >= MAX_CONSECUTIVE_TOOL_ERRORS) {
			ctx.abort();
		}
		return undefined;
	});

	pi.on("agent_start", async (_event, ctx) => {
		clearAgentTimer();
		agentTimer = setTimeout(() => ctx.abort(), MAX_AGENT_SECONDS * 1000);
		agentTimer.unref?.();
	});
	pi.on("agent_end", async () => clearAgentTimer());
	pi.on("agent_settled", async () => clearAgentTimer());
	pi.on("session_shutdown", async () => clearAgentTimer());
}
