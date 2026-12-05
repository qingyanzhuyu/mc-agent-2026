// 权限闸 + 只读分析工具 + 卡片工具。5 个角色：main(总控) advisor(参谋) innovator builder(执行者) reviewer(审核员)。
// 角色和卡号取自启动进程的环境变量 AIAMC_ROLE / AIAMC_CARD，模型不能自报。
import { spawn } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, readFileSync, realpathSync } from "node:fs";
import { dirname, join } from "node:path";
import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";

const KIT = import.meta.dir ?? dirname(new URL(import.meta.url).pathname);
const SESS = process.env.AIAMC_SESSION ?? "";
const REPO = process.env.AIAMC_REPO ?? "";
const ROLE = process.env.AIAMC_ROLE ?? "";
const CARD = process.env.AIAMC_CARD ?? "";
const DB = join(SESS, "game.sqlite");
// 2026-11-28 用户解冻了 client/runtime/skills base|registry|testing/planner decision/loop engine（main 上有版本可回退，合 main 仍由用户把关）
const FROZEN = [
	/(^|\/)AGENTS\.md/,
	/docs\/05-/, /pyproject\.toml/, /uv\.lock/, /omp-workflow\//, /cards\.jsonl/, /ledger\.jsonl/, /game\.sqlite/,
];
const CODER_OK = [/code\/mcagent\/(skills|loop|planner)\/\w+\.py$/, /code\/mcagent\/(client|runtime)\.py$/, /code\/tests\/test_\w+\.py$/, /docs\/0[46]-[^\/]*\.md$/];
const SECRET = /(^|\/)(\.env(\.(?!example)[\w.-]+)?|\.token\.json|auth\.json)$/;
const WRITE_TOOLS = new Set(["edit", "write", "apply_patch", "ast_edit"]);
const ANALYST = new Set(["main", "advisor", "innovator", "reviewer", "judge"]);
const HELPER = "coder-helper";

function paths(input: Record<string, unknown>): string[] {
	const out: string[] = [];
	for (const k of ["path", "file_path", "file"]) if (typeof input[k] === "string") out.push(input[k] as string);
	for (const v of Object.values(input)) {
		if (typeof v !== "string") continue;
		for (const m of v.matchAll(/^\[([^\]\n#]+)#[0-9A-Fa-f]{4}\]/gm)) out.push(m[1]);
		for (const m of v.matchAll(/^\*\*\* (?:Add|Update|Delete) File: (.+)$/gm)) out.push(m[1].trim());
	}
	if (Array.isArray(input.paths)) out.push(...(input.paths as string[]));
	return out.map(p => p.replace(/^\[|#[0-9A-F]{4}\]$/g, ""));
}
function run(cmd: string, args: string[], stdin?: string, ms = 120000, opt: { cwd?: string; env?: NodeJS.ProcessEnv } = {}): Promise<string> {
	return new Promise(done => {
		const p = spawn(cmd, args, { ...opt, stdio: ["pipe", "pipe", "pipe"] });
		let out = "", err = "", note = "";
		const timer = setTimeout(() => { note = `\n[error] 超时 ${ms / 1000}s`; p.kill("SIGKILL"); }, ms);
		p.stdout.on("data", d => { if (out.length < 4 << 20) out += d; });
		p.stderr.on("data", d => { if (err.length < 1 << 20) err += d; });
		p.on("error", e => { note = `\n[error] ${e.message}`; });
		p.on("close", () => {
			clearTimeout(timer);
			const text = `${out}${err ? `\n[stderr] ${err}` : ""}${note}`.trim();
			done(text.length > 20000 ? `${text.slice(0, 20000)}\n…(截断)` : text || "(无输出)");
		});
		p.stdin.on("error", () => {});
		p.stdin.end(stdin ?? "");
	});
}
const MAIN_BASH = /^(python3 -B \S*omp-workflow\/(watch|dispatch|gamelog|check_models|brief)\.py\b|git (-C \S+ )?(status|log|diff|show|branch --list|worktree list)\b|ls\b)/;
const NOTES = join(SESS, ROLE === "advisor" ? "参谋备忘.md" : "总控备忘.md");
function cardsCli(role: string, op: string, arg: string) {
	return run("python3", ["-B", join(KIT, "cards.py"), "--session", SESS, "--role", role, op, ...(arg ? [arg] : [])]);
}
async function cardLayer(): Promise<string> {
	// 12-03：卡上带 direct 的换网关加急卡和门禁（scope.py --arch）一致，按架构层放开白名单，冻结文件照样拦
	try { const c = JSON.parse(await cardsCli("x", "show", CARD)); return c.direct ? "arch" : (c.layer ?? ""); } catch { return ""; }
}

export default function (pi: ExtensionAPI) {
	const z = pi.zod;
	const reply = (text: string) => ({ content: [{ type: "text" as const, text }], details: {} });
	// 角色由启动进程定（omprole.py / start.sh 设的环境变量）；子 agent 一律不许开
	// 执行者开的 coder-helper 子代理（Codex）按执行者算：同一张卡、同样只能写这张卡的工作区
	const roleOf = (ctx: any): string => (ctx.agent?.kind === "main" ? ROLE || "main" : (ctx.agent?.name === HELPER && ROLE === "builder" ? "builder" : (ctx.agent?.name ?? "unknown")));

	pi.registerCommand("decline", {
		description: "否掉一张已热合入的卡，挂机会自动回退：/decline C-003",
		handler: async (args, ctx) => {
			const id = args.trim();
			if (!/^C-\d+$/.test(id)) return ctx.ui.notify("要写卡号，比如 /decline C-003", "error");
			appendFileSync(join(SESS, "cards.jsonl"), JSON.stringify({ id, declined: true, by: "用户", at: new Date().toLocaleString("sv-SE") }) + "\n");
			ctx.ui.notify(`${id} 已标为否决，挂机下一次轮间会回退`, "info");
		},
	});

	pi.registerTool({
		name: "game_query",
		label: "游戏数据",
		description: "只读查询游戏日志库。cmd: report 处境对照 | recur 连续几轮错误走势 | loss 损失账本 | const 从没变过/试过的 | moves 移动成功率与死磕 | sql 只读 SQL（表 runs state act obs ev skill death mv）",
		parameters: z.object({ cmd: z.enum(["report", "recur", "loss", "const", "moves", "sql"]), arg: z.string().optional() }),
		async execute(_id, p) {
			const extra = p.cmd === "const" ? [REPO] : p.arg ? [p.arg] : [];
			return reply(await run("python3", ["-B", join(KIT, "gamelog.py"), p.cmd, "--db", DB, ...extra]));
		},
	});
	pi.registerTool({
		name: "py_analyze",
		label: "只读分析",
		description: "在只读、断网的沙箱里跑一段 Python 统计脚本（可 import gamelog；DB、SESS、REPO 变量已给出；密钥文件不可见）。用于自定义切片、复核、查 git 历史。",
		parameters: z.object({ code: z.string() }),
		async execute(_id, p, _s, _u, ctx) {
			const who = roleOf(ctx);
			if (!ANALYST.has(who)) return reply(`拒绝：${who} 无分析权限`);
			const home = process.env.HOME ?? "/root";
			const masked = new Set<string>();
			for (const d of [REPO, join(SESS, "worktrees/fixer"), join(SESS, "worktrees/runner")])
				for (const f of ["code/mcagent/.env", ".env", "code/mcagent/.token.json", "tools/local-api-bridge/.env"])
					if (existsSync(join(d, f))) masked.add(realpathSync(join(d, f))); // 会话工作区里的 .env 是软链接，遮真身
			const mask = [...masked].filter(m => m.startsWith(`${REPO}/`) || m.startsWith(`${SESS}/`)).flatMap(m => ["--ro-bind", "/dev/null", m]);
			const pre = `import sys;sys.path.insert(0,${JSON.stringify(KIT)});DB=${JSON.stringify(DB)};SESS=${JSON.stringify(SESS)};REPO=${JSON.stringify(REPO)}\n`;
			return reply(await run("bwrap", ["--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp", "--tmpfs", home, "--tmpfs", "/run",
				"--ro-bind", REPO, REPO, "--ro-bind", SESS, SESS, "--ro-bind", KIT, KIT, ...mask, "--unshare-all", "--die-with-parent", "--clearenv",
				"--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/tmp", "python3", "-B", "-"], pre + p.code, 300000));
		},
	});
	pi.registerTool({
		name: "cards",
		label: "卡片",
		description: "卡片队列。op: list(arg=状态，可空格分开多个) | show(arg=卡号) | add(arg=JSON，字段 title layer(goal/skill/arch/bug) today change why expect test files[] 可选 metric priority detail) | note(arg={\"id\":..,\"lesson\":..}) | edit(arg={\"id\":..,\"reason\":为什么改, 再加要改的字段 title/change/why/expect/test/files/layer/metric/detail/today}，只能改想法池/排队/扣下/输了/丢了的卡，输了丢了的改完回想法池；innovator 不能改用户提的卡) | queue/hold/drop(arg={\"id\":..,\"priority\":..,\"why\":..}，只有总控)。状态由程序推进，谁能做什么由程序判。",
		parameters: z.object({ op: z.enum(["list", "show", "add", "note", "edit", "queue", "hold", "drop"]), arg: z.string().optional() }),
		async execute(_id, p, _s, _u, ctx) {
			const who = roleOf(ctx);
			if ((who === "builder" || who === "triage") && !["list", "show"].includes(p.op)) return reply("拒绝：执行者和分诊员只能看卡");
			return reply(await cardsCli(who, p.op, p.arg ?? ""));
		},
	});

	pi.registerTool({
		name: "remember",
		label: "记备忘",
		description: "把用户的长期要求或决定记进备忘（总控、参谋各一份；压缩上下文、重启后会自动带回来）。一条一句，只记用户说的，不记技术结论（结论在卡片里）。",
		parameters: z.object({ text: z.string() }),
		async execute(_id, p, _s, _u, ctx) {
			if (!["main", "advisor"].includes(roleOf(ctx))) return reply("拒绝：只有总控和参谋能记");
			const t = p.text.replace(/\s+/g, " ").trim().slice(0, 300);
			if (!t) return reply("空的，没记");
			appendFileSync(NOTES, `- ${new Date().toLocaleString("sv-SE").slice(0, 16)} ${t}\n`);
			return reply("已记");
		},
	});
	// 压缩之后把事实重新交给总控：备忘、待办、挂机状态都从文件来，不靠摘要记性
	pi.on("session_compact", async (_e: any, ctx: any) => {
		const who = roleOf(ctx);
		if (!["main", "advisor"].includes(who)) return;
		const notes = existsSync(NOTES) ? readFileSync(NOTES, "utf8").slice(-4000) : "（无）";
		let soak = "（读不到 state.json）";
		try {
			const st = JSON.parse(readFileSync(join(SESS, "state.json"), "utf8"));
			soak = `已完成 ${st.episodes.length} 轮，热合入 ${JSON.stringify((st.hot ?? []).slice(-3).map((h: any) => [h.id, h.status]))}，env_down=${st.env_down}`;
		} catch {}
		pi.sendMessage({ customType: "aiamc-state", display: true, content: `上下文刚压缩过。以下是程序给的现状，和摘要冲突时以这里为准。\n用户的长期要求：\n${notes}\n卡片：\n${(await cardsCli(who, "list", "")).slice(0, 4000)}\n挂机：${soak}` + (who === "main" ? "\nwatch 还在跑就不用重启。" : "") }, { deliverAs: "nextTurn" });
	});
	// 角色都由 dispatch.py 起；唯一例外：执行者可以开 coder-helper（Codex）子代理帮它并行查代码、写测试、跑测试
	pi.on("before_subagent_spawn", async (event: any, ctx: any) => {
		if (ROLE === "builder" && ctx.agent?.kind === "main" && event.agent === HELPER) return;
		return { block: true, reason: `角色由 dispatch.py 派，${roleOf(ctx)} 不能开 ${event.agent}` + (ROLE === "builder" ? `（执行者只能开 ${HELPER}）` : "") };
	});
	pi.on("tool_call", async (event, ctx) => {
		const who = roleOf(ctx);
		const input = event.input as Record<string, unknown>;
		if (event.toolName === "report_issue") return { block: true, reason: "本项目不向外上报工具问题" };
		const ps = paths(input);
		if (ps.some(p => SECRET.test(p.replace(/:[\d,+-]+$/, "")))) return { block: true, reason: "密钥文件不可访问" };
		if (event.toolName === "write" && ps.some(p => /^xd:\/\//.test(p) && !/^xd:\/\/(game_query|py_analyze|cards|remember|todo|wait)\/?$/.test(p)))
			return { block: true, reason: "不能经 xd:// 转发其他工具" };
		if (event.toolName === "bash" && /cards\.py|cards\.jsonl|ledger\.jsonl|flow\.json|game\.sqlite.*(>|rm )|\.env\b|\.token\.json/.test(String(input.command ?? "")))
			return { block: true, reason: "卡片、流程参数和密钥只能走专用工具" };
		if (event.toolName === "bash" && who === "main" && (!MAIN_BASH.test(String(input.command ?? "").trim()) || /[;&|<>`$\n]/.test(String(input.command ?? ""))))
			return { block: true, reason: "总控的 bash 只能跑 watch.py、dispatch.py、gamelog.py、brief.py、check_models.py 和只读 git" };
		if (event.toolName === "bash" && who === "reviewer" && (!/^(uv run (--project \S+ )?python -m (compileall|unittest|mcagent\.smoke --dry)|python3 (-B )?\S*scope\.py |git (-C \S+ )?(status|diff|log|show))/.test(String(input.command ?? "").trim()) || /[;&|<>`$\n]/.test(String(input.command ?? ""))))
			return { block: true, reason: "审核员只能逐条跑只读 git、scope.py 和测试命令（用 bash 的 cwd 参数，不要 cd / 管道）" };
		if (event.toolName === "bash" && !["main", "reviewer", "builder"].includes(who)) return { block: true, reason: `${who} 没有 bash` };
		if (!WRITE_TOOLS.has(event.toolName)) return;
		const files = ps.filter(p => !/^(agent|proc|xd|local):\/\//.test(p));
		if (event.toolName === "write" && ps.length && !files.length) return;
		if (who !== "builder") return { block: true, reason: `${who} 没有写文件权限` };
		if (!/^C-\d+$/.test(CARD)) return { block: true, reason: "没有分到卡，不能写" };
		if (!files.length) return { block: true, reason: "无法识别目标文件，拒绝写入" };
		const root = `${SESS}/variants/${CARD}/`;
		const arch = (await cardLayer()) === "arch";
		for (const f of files) {
			if (f.includes("..") || !f.startsWith(root)) return { block: true, reason: `只能写这张卡的工作区 ${root} 下的文件（用绝对路径）` };
			const rel = f.slice(root.length - 1);
			if (FROZEN.some(r => r.test(rel))) return { block: true, reason: `${f} 是冻结文件（团队契约或依赖环境）：别动它，换个做法；做不到就返回 BLOCKED 说明原因` };
			if (!arch && !CODER_OK.some(r => r.test(rel))) return { block: true, reason: `${f} 不在白名单（skills/loop/planner、tests、docs/04 06）；要改别处，卡的 layer 得是 arch` };
		}
	});
}
