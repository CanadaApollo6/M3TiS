/**
 * metis stats bar: live speed from the local M3TiS engine, shown under Pi's editor.
 *
 * `metis` writes this file and starts Pi with `-e <file>` and M3TIS_URL set to the server it started.
 * The bar polls GET /stats: fast while the engine works, slowly while it is idle.
 */

import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { truncateToWidth, visibleWidth } from "@earendil-works/pi-tui";

type Live = { phase: "idle" | "prefill" | "decode"; elapsed_secs: number; prompt_tokens: number; gen_tokens: number; decode_tps: number };
type Last = {
	prompt_tokens: number; cached_tokens: number; from_disk: boolean; prefill_secs: number; prefill_tps: number;
	gen_tokens: number; decode_secs: number; decode_tps: number; tok_per_round: number; accept_pct: number;
	vram_hit_pct: number; disk_gb: number; finished_unix: number;
};
type Stats = { model: string; max_ctx: number; live: Live; last: Last | null; totals: { requests: number; prompt_tokens: number; gen_tokens: number } };

const BASE = (process.env.M3TIS_URL ?? "http://127.0.0.1:8080").replace(/\/v1\/?$/, "").replace(/\/$/, "");
const SPARK = "▁▂▃▄▅▆▇█";
const SPINNER = ["◐", "◓", "◑", "◒"];

const fmtN = (n: number) => (n >= 10_000 ? `${(n / 1000).toFixed(0)}K` : n >= 1000 ? `${(n / 1000).toFixed(1)}K` : `${Math.round(n)}`);
const fmtS = (s: number) => (s >= 60 ? `${Math.floor(s / 60)}m${Math.round(s % 60)}s` : `${s.toFixed(1)}s`);

export default function metisStats(pi: ExtensionAPI) {
	let stats: Stats | null = null;
	let offline = false;
	let history: number[] = []; // decode tok/s of finished replies, oldest first
	let lastSeen = 0;
	let frame = 0;
	let timer: ReturnType<typeof setTimeout> | undefined;
	let requestRender: (() => void) | undefined;
	let stopped = false;
	let inflight = false;

	async function poll() {
		if (stopped || inflight) return;
		inflight = true;
		if (timer) clearTimeout(timer);
		try {
			const res = await fetch(`${BASE}/stats`, { signal: AbortSignal.timeout(900) });
			stats = (await res.json()) as Stats;
			offline = false;
			const last = stats.last;
			if (last && last.finished_unix !== lastSeen && last.decode_tps > 0) {
				lastSeen = last.finished_unix;
				history = [...history, last.decode_tps].slice(-24);
			}
		} catch {
			offline = true;
		}
		inflight = false;
		frame++;
		requestRender?.();
		const busy = stats?.live.phase !== "idle" && !offline;
		timer = setTimeout(poll, busy ? 200 : 1000);
	}

	pi.on("session_start", async (_event, ctx) => {
		if (!ctx.hasUI) return;
		try {
			ctx.ui.setTitle(`∞ M3TiS · ${process.env.M3TIS_MODEL ?? "local"}`);
		} catch {}
		ctx.ui.setWidget(
			"metis-stats",
			(tui, theme) => {
				requestRender = () => tui.requestRender();
				const c = (role: string, text: string) => {
					try {
						return theme.fg(role as never, text);
					} catch {
						return text;
					}
				};
				const sep = c("dim", "  │  ");
				const spark = () => {
					if (history.length < 2) return "";
					const lo = Math.min(...history);
					const hi = Math.max(...history);
					const bars = history.map((v) => SPARK[hi > lo ? Math.round(((v - lo) / (hi - lo)) * (SPARK.length - 1)) : 3]).join("");
					return " " + c("accent", bars);
				};
				return {
					invalidate() {},
					render(width: number): string[] {
						const brand = c("accent", "∞") + " " + theme.bold(c("text", "M3TiS")) + " " + c("accent", stats?.model ?? "");
						if (offline || !stats) {
							return [truncateToWidth(`${brand}${sep}${c("error", "engine offline")} ${c("dim", BASE)}`, width)];
						}
						const { live, last, totals, max_ctx } = stats;
						const parts: string[] = [];
						if (live.phase === "prefill") {
							parts.push(`${c("warning", SPINNER[frame % 4])} ${c("warning", "prefill")} ${fmtN(live.prompt_tokens)} tok ${c("dim", fmtS(live.elapsed_secs))}`);
						} else if (live.phase === "decode") {
							parts.push(`${c("success", "●")} ${c("success", `${live.decode_tps.toFixed(1)} tok/s`)} ${c("dim", `${fmtN(live.gen_tokens)} tok · ${fmtS(live.elapsed_secs)}`)}`);
						} else if (last) {
							parts.push(`${c("success", `${last.decode_tps.toFixed(1)} tok/s`)}${spark()}`);
						} else {
							parts.push(c("dim", "ready"));
						}
						if (last) {
							const cached = last.cached_tokens > 0 ? c("dim", ` · ${fmtN(last.cached_tokens)} cached${last.from_disk ? " (disk)" : ""}`) : "";
							parts.push(`${c("dim", "prefill")} ${fmtN(last.prefill_tps)} tok/s ${c("dim", fmtS(last.prefill_secs))}${cached}`);
							if (last.tok_per_round > 0) {
								parts.push(`${c("dim", "draft")} ${last.tok_per_round.toFixed(2)} tok/rd ${c("dim", `${last.accept_pct.toFixed(0)}%`)}`);
							}
							const vram = last.vram_hit_pct >= 99.95 ? c("success", "100%") : c("warning", `${last.vram_hit_pct.toFixed(1)}%`);
							const disk = last.disk_gb > 0 ? c("warning", ` · ${last.disk_gb.toFixed(2)} GB disk`) : "";
							parts.push(`${c("dim", "vram hit")} ${vram}${disk}`);
							const ctxTok = last.prompt_tokens + last.gen_tokens;
							const pct = max_ctx > 0 ? (100 * ctxTok) / max_ctx : 0;
							parts.push(`${c("dim", "ctx")} ${c(pct > 80 ? "warning" : "text", `${fmtN(ctxTok)}/${fmtN(max_ctx)}`)}`);
						}
						if (totals.requests > 0) parts.push(c("dim", `${totals.requests} replies · ${fmtN(totals.gen_tokens)} tok`));
						// One line when it fits; otherwise wrap whole fields onto more lines under the brand.
						const indent = " ".repeat(Math.min(visibleWidth("∞ M3TiS "), 8));
						const lines: string[] = [];
						let cur = brand;
						for (const part of parts) {
							const next = `${cur}${sep}${part}`;
							if (visibleWidth(next) <= width || cur === brand) {
								cur = next;
							} else {
								lines.push(cur);
								cur = indent + part;
							}
						}
						lines.push(cur);
						return lines.map((l) => truncateToWidth(l, width));
					},
				};
			},
			{ placement: "belowEditor" },
		);
		void poll();
	});

	pi.on("agent_start", async () => {
		// Poll right away so the prefill indicator appears without waiting for the idle interval.
		void poll();
	});

	pi.on("session_shutdown", async () => {
		stopped = true;
		if (timer) clearTimeout(timer);
	});
}
