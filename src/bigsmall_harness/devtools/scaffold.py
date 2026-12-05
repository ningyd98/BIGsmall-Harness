"""生成零 GPU 可运行的中文具身应用脚手架。"""

from __future__ import annotations

from pathlib import Path

_APP = """name: 桌面机械臂工作站
description: 使用仿真机械臂验证具身应用的开发入口
driver:
  name: fake_arm
skills: [observe_workspace, hold_position, check_workspace]
skill_file: skills.py
stage: simulation
"""

_SKILLS = '''"""工作站的本地技能。"""

from collections.abc import Iterable
from typing import Any

from bigsmall_harness.schemas import ActionPayload
from bigsmall_harness.skills import SkillContext, skill


@skill(name="check_workspace", description="读取工作区在线观测", preconditions=("scene_ready",))
def check_workspace(context: SkillContext, inputs: dict[str, Any]) -> Iterable[ActionPayload]:
    del inputs
    yield ActionPayload(action_id=f"scan-{context.observation.observation_id}", kind="observe")
'''

_TEST = """from pathlib import Path

from bigsmall_harness.app import AppSpec, EmbodiedApp


def test_workstation(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1] / "app.yaml"
    spec = AppSpec.from_yaml(source).model_copy(update={"session_root": tmp_path})
    app = EmbodiedApp(spec)
    try:
        assert app.run_once("观察工作区").status == "SUCCEEDED"
    finally:
        app.stop()
"""

_README = """# 桌面机械臂工作站

本应用使用 `fake_arm` 仿真，无需 GPU。先安装 BIGsmall-Harness，然后在本目录运行：

```bash
bigsmall-harness app run --app app.yaml '保持姿态'
bigsmall-harness skill run check_workspace --app app.yaml
bigsmall-harness studio --app app.yaml
```

打开 `http://127.0.0.1:7860`，提交「观察工作区」，查看相机与任务状态。
使用 `skills.py` 声明技能契约，使用 `app.yaml` 配置驱动、技能与安全阶段。
"""


def scaffold_workstation(project_dir: Path) -> Path:
    if project_dir.exists() and (not project_dir.is_dir() or any(project_dir.iterdir())):
        raise FileExistsError(f"脚手架目录已有内容：{project_dir}")
    project_dir.mkdir(parents=True, exist_ok=True)
    for name, data in {
        "app.yaml": _APP,
        "skills.py": _SKILLS,
        "README.md": _README,
        "tests/test_app.py": _TEST,
    }.items():
        target = project_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as output:
            output.write(data)
    return project_dir
