"""套件用到的几个根目录，统一从这里取，别在各文件里写死本机路径。

- 放在仓库里（mc-agent-2026/tools/omp-workflow）时：仓库根 = 上两级，工作目录根 = 仓库的上一级。
- 原地部署（aiamc/omp-workflow，和仓库并列）时：工作目录根 = 上一级，仓库 = 工作目录根/mc-agent-2026。
- 都可以用环境变量 AIAMC_ROOT / AIAMC_REPO 覆盖。
"""
import os
from pathlib import Path

KIT = Path(__file__).resolve().parent
_in_repo = KIT.parent.name == "tools" and (KIT.parent.parent / "code" / "mcagent").is_dir()
AIAMC = Path(os.environ.get("AIAMC_ROOT") or (KIT.parent.parent.parent if _in_repo else KIT.parent))
REPO = Path(os.environ.get("AIAMC_REPO") or (KIT.parent.parent if _in_repo else AIAMC / "mc-agent-2026"))
LOGS = REPO / "code" / "mcagent" / "logs"
SOAK = LOGS / "soak-omp"      # 卡片队列与挂机会话目录
MATCH = LOGS / "match"         # 正式赛守护的运行根目录
