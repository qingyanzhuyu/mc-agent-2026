#!/usr/bin/env python3
"""比赛热修（12-05 用户「给 Codex 临场修复，不再放测试服试，直接迅速替换原有代码」）。

接替挂机 soak.py 里「热合入」那一步（比赛时挂机要停掉）：
  派工的执行者（Codex）写卡 → 派工门禁（编译 + 全量单测）过 → 卡变成 merge
  → 本程序把卡的提交摘到比赛分支（fixer 工作区，开赛前切过去）上 → 编译 + 全量单测（卡的基线就是当前最新版时直接沿用门禁结果）
  → 推进 state.json 的 hot_tip（之后的执行者都在新版本上写）→ 卡记成 kept
  → 打包成比赛待换版本：<比赛目录>/staged/{code/, VERSION, tests_ok}，守护 match_run 会在安全时机换上
    （新版本 3 分钟内出问题它会自动退回上一版）。

比赛分支和测试分支分开（12-05 用户「搞比赛分支，和这些测试分支分开算」）：
  派工的执行者总是在 fixer 工作区当前 HEAD 上开卡。比赛开始前用 --setup-branch 把 fixer 工作区切到比赛分支
  match-1205（从最后合好的 main 开），之后热修只往比赛分支上摘，测试分支 feat/soak-omp-de7 停在开赛前不动。
  本程序发现 fixer 工作区不在比赛分支上就拒绝合卡。比赛结束后 --restore-branch 切回测试分支。

不连服务器、不碰 bot 进程，只做 git、单测和文件。挂机 soak.py 还在跑时拒绝启动（它也用 fixer 工作区）。

用法：
  python3 match_fix.py --match-root <比赛目录>            # 常驻，每 20 秒看一次
  python3 match_fix.py --setup-branch <main 的提交>       # 开赛前一次：fixer 工作区切到比赛分支 match-1205
  python3 match_fix.py --match-root <比赛目录> --once     # 只跑一轮
  python3 match_fix.py --match-root <比赛目录> --stage-now          # 不等卡，直接把比赛分支当前版本打包待换
  python3 match_fix.py --match-root <比赛目录> --restage <旧版本号>  # 回退：把 versions/<旧版本号> 换个新名字重新待换
  python3 match_fix.py --restore-branch                    # 赛后：fixer 工作区切回测试分支 feat/soak-omp-de7
可选：--min-gap 600（两次待换至少隔多少秒，攒一批再换，少掉线）  --dry（只说要做什么）
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import io
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cards  # noqa: E402

from _root import REPO  # noqa: E402  仓库根，见 _root.py
S = REPO / "code/mcagent/logs/soak-omp"
WS = S / "worktrees/fixer"
STATUS = S / "match_fix.json"
LOG_KEEP = 60
MATCH_BRANCH = "match-1205"
TEST_BRANCH = "feat/soak-omp-de7"


def now() -> str:
    return time.strftime("%H:%M:%S")


def git(*args, cwd=WS, check=True) -> str:
    r = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {(r.stderr or r.stdout).strip()[-300:]}")
    return r.stdout.strip()


class Fixer:
    def __init__(self, match_root: Path, min_gap: float, dry: bool):
        self.root = match_root
        self.min_gap = min_gap
        self.dry = dry
        self.no_stage = False
        self.status = self._load_status()

    # ---------- 状态（给比赛前端看） ----------
    def _load_status(self) -> dict:
        try:
            return json.loads(STATUS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"log": [], "last_stage_at": 0, "pending_cards": []}

    def note(self, msg: str, **extra) -> None:
        line = f"{now()} {msg}"
        print(line, flush=True)
        log = self.status.setdefault("log", [])
        log.append({"t": time.time(), "msg": msg, **extra})
        del log[:-LOG_KEEP]
        self.save()

    def save(self) -> None:
        self.status["updated_at"] = time.time()
        self.status["hot_tip"] = self.hot_tip()
        tmp = STATUS.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.status, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(STATUS)

    def hot_tip(self) -> str:
        try:
            return json.loads((S / "state.json").read_text(encoding="utf-8")).get("hot_tip") or ""
        except (OSError, ValueError):
            return ""

    def set_hot_tip(self, sha: str) -> None:
        p = S / "state.json"
        st = json.loads(p.read_text(encoding="utf-8"))
        st["hot_tip"] = sha
        tmp = p.with_suffix(".match_fix.tmp")
        tmp.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)

    # ---------- 单测 ----------
    def _fast_gate_tests(self, commits: list[str] | None = None) -> list[str]:
        tests_dir, picked, stems = WS / "code" / "tests", [], []
        revs = [f"{commits[0]}^..{commits[-1]}"] if commits else ["HEAD~1..HEAD"]
        r = subprocess.run(["git", "-C", str(WS), "diff", "--name-only", *revs], capture_output=True, text=True)
        for raw in (r.stdout or "").splitlines():
            p = Path(raw.strip())
            if p.parts[:2] == ("code", "tests") and p.name.startswith("test_") and p.suffix == ".py" and (WS / p).is_file():
                rel = f"tests/{p.name}"
                if rel not in picked:
                    picked.append(rel)
            elif p.parts[:2] == ("code", "mcagent") and p.suffix == ".py":
                cand = tests_dir / f"test_{p.stem}.py"
                if cand.is_file():
                    rel = f"tests/{cand.name}"
                    if rel not in stems:
                        stems.append(rel)
        if picked:
            return picked
        if stems:
            return stems
        if (tests_dir / "test_objective_strategy.py").is_file():
            return ["tests/test_objective_strategy.py"]
        return []

    def run_tests(self, commits: list[str] | None = None) -> tuple[bool, str]:
        code = WS / "code"
        run = ["uv", "run", "--project", str(REPO), "python"]
        env = {**os.environ, "PYTHONPATH": f"{code}:{code / 'tests'}"}
        steps: list[tuple[list[str], int]] = [(run + ["-m", "compileall", "-q", "mcagent", "tests"], 300)]
        if cards.flow().get("fast_gate"):
            targeted = self._fast_gate_tests(commits)
            if targeted:
                steps.append((run + ["-m", "unittest", *targeted], 600))
        else:
            par = str(Path(__file__).resolve().parent / "tools" / "parallel_unittest.py")
            steps.append((run + ["-B", par, "-s", "tests", "-j", "8"], 1200))
        out = []
        for cmd, limit in steps:
            try:
                r = subprocess.run(cmd, cwd=code, env=env, capture_output=True, text=True, timeout=limit)
            except subprocess.TimeoutExpired:
                return False, f"{' '.join(cmd[-3:])} 超过 {limit}s"
            tail = (r.stdout + r.stderr)[-3000:]
            out.append(tail)
            if r.returncode:
                return False, "\n".join(out)
        return True, "\n".join(out)

    # ---------- 合卡 ----------
    def merge_cards(self) -> list[str]:
        """把 merge 状态的卡摘到测试分支并跑单测；返回合进去的卡号。"""
        db = cards.load(S)
        pend = [c for c in cards.by_status(db, "merge")]
        if git("rev-parse", "--abbrev-ref", "HEAD") != MATCH_BRANCH:
            self.note(f"fixer 工作区不在比赛分支 {MATCH_BRANCH} 上，不合卡（先 --setup-branch）")
            return []
        pend = [c for c in pend if not (c.get("base_on") and (db.get(c["base_on"]) or {}).get("status") not in ("kept", "probation"))]
        # 12-05 14:15 用户「不是比赛时出现的问题，写好了不用自动合，先放着」：卡上 hold_merge 的写完过门禁就停在 merge，不合进比赛分支、不打包
        pend = [c for c in pend if not c.get("hold_merge")]
        if not pend:
            return []
        if git("status", "--porcelain"):
            self.note("测试分支工作区不干净，这轮不合")
            return []
        merged = []
        for c in sorted(pend, key=lambda c: int(c.get("priority", 50))):
            head = git("rev-parse", "HEAD")
            if not c.get("sha") or not c.get("base"):
                continue
            commits = git("rev-list", "--reverse", f"{c['base']}..{c['sha']}").split()
            if not commits:
                self.note(f"{c['id']} 卡上没有提交，跳过")
                continue
            if self.dry:
                self.note(f"[dry] 会合 {c['id']}（{len(commits)} 个提交）")
                continue
            ok, how = cards.pick(WS, commits)
            if not ok:
                git("reset", "--hard", head)
                self.redo(c, f"比赛热修：和测试分支冲突，要在最新版本上重做：{how[:200]}")
                continue
            same_base = c["base"] == head and how == "直接摘上"
            if same_base:
                passed, out = True, "卡的基线就是当前最新版，沿用派工门禁的全量单测结果"
            else:
                self.note(f"{c['id']} 摘到 {head[:7]} 上（{how}），跑编译和单测…")
                passed, out = self.run_tests(commits)
            if not passed:
                git("reset", "--hard", head)
                self.redo(c, "比赛热修：合到最新版本后单测不过，要重做", feedback=out[-2500:])
                continue
            new = git("rev-parse", "HEAD")
            self.set_hot_tip(new)
            with cards.locked(S):
                cards.put(S, {"id": c["id"], "status": "kept", "merged": new,
                              "reason": f"比赛热修：合入 {new[:7]}，待换上线"}, "match_fix")
            self.status.setdefault("pending_cards", []).append(c["id"])
            merged.append(c["id"])
            self.note(f"{c['id']} 合入测试分支 {new[:7]}：{(c.get('title') or '')[:40]}", card=c["id"])
        return merged

    def redo(self, c: dict, why: str, feedback: str = "") -> None:
        with cards.locked(S):
            cards.put(S, {"id": c["id"], "status": "queued", "redo": True, "keep_redo": True,
                          "reason": why[:300], **({"feedback": feedback} if feedback else {})}, "match_fix")
        self.note(f"{c['id']} 退回重做：{why[:80]}", card=c["id"])

    # ---------- 打包待换 ----------
    def stage(self, sha: str | None = None, *, version: str | None = None, src_code: Path | None = None,
              force: bool = False) -> str | None:
        staged = self.root / "staged"
        if staged.exists():
            self.note("上一份待换版本还没被守护取走，这次先不打包")
            return None
        if not force and time.time() - float(self.status.get("last_stage_at") or 0) < self.min_gap:
            return None
        sha = sha or git("rev-parse", "HEAD")
        version = version or f"fix-{time.strftime('%m%d-%H%M')}-{sha[:7]}"
        if self.dry:
            self.note(f"[dry] 会打包 {version}")
            return version
        tmp = self.root / f".staging-{version}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        try:
            if src_code is not None:
                shutil.copytree(src_code, tmp / "code", symlinks=False,
                                ignore=shutil.ignore_patterns("__pycache__", ".env*", ".token*", "logs"))
                tests = "回退：重新发布已归档版本，沿用它原来的单测结果\n"
                old_ok = src_code.parent / "tests_ok"
                if old_ok.is_file():
                    tests += old_ok.read_text(encoding="utf-8", errors="replace")
            else:
                data = subprocess.run(["git", "-C", str(WS), "archive", sha, "code"], capture_output=True, check=True).stdout
                with tarfile.open(fileobj=io.BytesIO(data)) as tf:
                    tf.extractall(tmp, filter="data")
                tests = self.status.get("last_tests_ok") or ""
                if not tests or self.status.get("last_tests_sha") != sha:
                    self.note(f"打包前在 {sha[:7]} 上补跑一次全量单测…")
                    head = git("rev-parse", "HEAD")
                    if head != sha:
                        raise RuntimeError(f"测试分支已经到了 {head[:7]}，不是要打包的 {sha[:7]}")
                    passed, tests = self.run_tests()
                    if not passed:
                        raise RuntimeError("全量单测不过，不打包：" + tests[-300:])
            for entry in ("mcagent/__init__.py", "mcagent/loop/__main__.py"):
                if not (tmp / "code" / entry).is_file():
                    raise RuntimeError(f"打包内容缺 {entry}")
            for bad in list((tmp / "code").rglob(".env*")) + list((tmp / "code").rglob(".token*")):
                bad.unlink()
            (tmp / "VERSION").write_text(version + "\n", encoding="utf-8")
            (tmp / "tests_ok").write_text(tests, encoding="utf-8")
            tmp.rename(staged)
        except Exception as x:
            shutil.rmtree(tmp, ignore_errors=True)
            self.note(f"打包失败：{str(x)[:200]}")
            return None
        self.status["last_stage_at"] = time.time()
        self.status["staged"] = {"version": version, "sha": sha, "at": time.time(),
                                 "cards": self.status.get("pending_cards", [])}
        self.status["pending_cards"] = []
        self.note(f"已放进待换目录：{version}，守护会在下次安全时机换上", version=version)
        return version

    def one_round(self) -> None:
        merged = self.merge_cards()
        if merged and not self.dry:
            # 合完卡刚跑过全量单测（或沿用了门禁结果），记下来打包时不用再跑
            self.status["last_tests_sha"] = git("rev-parse", "HEAD")
            self.status["last_tests_ok"] = "\n".join(f"{now()} 比赛热修合入 {c}" for c in merged) + "\n派工门禁 + 合入后全量单测通过\n"
        if self.status.get("pending_cards") and not self.no_stage:
            self.stage()
        self.save()


def soak_running() -> bool:
    out = subprocess.run(["pgrep", "-af", "soak.py"], capture_output=True, text=True).stdout
    return any("soak.py" in ln and "pgrep" not in ln for ln in out.splitlines())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match-root", type=Path, help="比赛目录（match_run 的 --run-root）")
    ap.add_argument("--setup-branch", metavar="COMMIT", help=f"开赛前：fixer 工作区从 COMMIT 开出并切到 {MATCH_BRANCH}")
    ap.add_argument("--restore-branch", action="store_true", help=f"赛后：fixer 工作区切回 {TEST_BRANCH}")
    ap.add_argument("--interval", type=float, default=20)
    ap.add_argument("--min-gap", type=float, default=600, help="两次待换至少隔多少秒")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--no-stage", action="store_true", help="开赛前用：只把卡合进比赛分支，不打包待换（开赛时 bot 直接从比赛分支最新版起）")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--stage-now", action="store_true", help="直接把比赛分支当前版本打包待换")
    ap.add_argument("--restage", metavar="VERSION", help="回退：把 versions/<VERSION> 换个新名字重新待换")
    a = ap.parse_args()
    if soak_running() and not a.dry:
        print("挂机 soak.py 还在跑：它也用 fixer 工作区，先停掉挂机再开比赛热修", file=sys.stderr)
        return 2
    if a.setup_branch or a.restore_branch:
        if git("status", "--porcelain"):
            print("fixer 工作区有没提交的改动，不切分支", file=sys.stderr)
            return 1
        if a.restore_branch:
            git("checkout", TEST_BRANCH)
            print(f"fixer 工作区已切回 {TEST_BRANCH}（{git('rev-parse', '--short', 'HEAD')}）；比赛分支 {MATCH_BRANCH} 保留")
            return 0
        sha = git("rev-parse", a.setup_branch)
        if git("branch", "--list", MATCH_BRANCH):
            print(f"{MATCH_BRANCH} 已经存在（{git('rev-parse', '--short', MATCH_BRANCH)}），不重建；要从新提交开请先手动改名", file=sys.stderr)
            return 1
        git("checkout", "-b", MATCH_BRANCH, sha)
        p = S / "state.json"
        st = json.loads(p.read_text(encoding="utf-8"))
        st["hot_tip_before_match"] = st.get("hot_tip")
        st["hot_tip"] = sha
        tmp = p.with_suffix(".match_fix.tmp")
        tmp.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
        print(f"fixer 工作区已切到比赛分支 {MATCH_BRANCH}，起点 {sha[:7]}；测试分支 {TEST_BRANCH} 停在 {git('rev-parse', '--short', TEST_BRANCH)}")
        return 0
    if not a.match_root:
        ap.error("要给 --match-root")
    root = a.match_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    fx = Fixer(root, a.min_gap, a.dry)
    fx.no_stage = a.no_stage
    if a.restage:
        src = root / "versions" / a.restage / "code"
        if not src.is_dir():
            print(f"找不到 {src}", file=sys.stderr)
            return 1
        ver = f"back-{time.strftime('%m%d-%H%M')}-{a.restage}"[:120]
        return 0 if fx.stage(version=ver, src_code=src, force=True) else 1
    if a.stage_now:
        return 0 if fx.stage(force=True) else 1
    fx.note(f"比赛热修启动：比赛目录 {root}，测试分支 {git('rev-parse', '--short', 'HEAD')}，两次待换至少隔 {int(a.min_gap)} 秒")
    while True:
        try:
            fx.one_round()
        except Exception as x:  # 不能因为一次 git/单测异常整个停掉
            fx.note(f"这一轮出错：{str(x)[:200]}")
        if a.once:
            return 0
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
