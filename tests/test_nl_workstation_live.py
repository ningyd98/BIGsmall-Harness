from __future__ import annotations

import json
from pathlib import Path
from time import monotonic

import httpx
import pytest

from bigsmall_harness.app import AppSpec, EmbodiedApp
from bigsmall_harness.drivers import EnvAdapterDriver

_PICK = "麻烦先巡视桌面辨认方块的位置，随后把它捡起，安放在绿框内。"
_HOME = "机械臂先回原点休息一下。"
_SCAN = "看看现在桌上东西还在不在。"


@pytest.mark.bigsmall_mujoco
@pytest.mark.ollama_live
def test_local_ollama_plans_three_free_chinese_workstation_requests(tmp_path: Path) -> None:
    root = Path(__file__).parents[1]
    if not (root.parent / "BIGsmall" / ".venv/bin/python").is_file():
        pytest.skip("没有同级 BIGsmall 的 MuJoCo EGL 运行时")
    try:
        with httpx.Client(timeout=1, trust_env=False) as client:
            available = client.get("http://127.0.0.1:11434/api/tags")
            available.raise_for_status()
    except httpx.HTTPError:
        pytest.skip("本机 Ollama 未就绪")

    sample = root / "apps/tabletop_arm_workstation"
    spec = AppSpec.from_yaml(sample / "app.yaml", profile=sample / "profiles/mujoco_franka.yaml")
    assert all(
        not any(
            kw.casefold() in command.casefold()
            for route in spec.mission_routes
            for kw in route.keywords
        )
        for command in (_PICK, _HOME, _SCAN)
    )
    (profile,) = [m for m in spec.models if m.tier == "edge"]
    assert profile.provider == "ollama" and profile.tier == "edge"
    installed = {item["name"] for item in available.json()["models"]}
    assert profile.model in installed, f"本机 Ollama 缺少演示使用的模型 {profile.model}"
    local = profile.model_copy(update={"base_url": "http://127.0.0.1:11434"})
    spec = spec.model_copy(update={"session_root": tmp_path, "models": (local,)})
    app = EmbodiedApp(spec, source_path=sample / "app.yaml")
    try:
        for command in (_PICK, _HOME, _SCAN):
            started = monotonic()
            mission = app.run_once(command, timeout_s=120)
            assert mission.status == "SUCCEEDED", (mission.detail, mission.steps)
            (event,) = [
                e
                for e in app.events.since(0)
                if e.type == "mission_plan" and e.mission_id == mission.mission_id
            ]
            assert event.payload["planner_source"] == "edge_llm"
            assert event.payload["model_name"] == profile.model
            assert any("\u3400" <= char <= "\u9fff" for char in event.payload["reasoning_summary"])
            skills = [step["skill_name"] for step in event.payload["steps"]]
            observation_skills = {"scan_workspace", "locate_object"}
            if command == _PICK:
                assert skills == [
                    "scan_workspace",
                    "locate_object",
                    "approach_grasp",
                    "grasp",
                    "transport_and_place",
                ]
            elif command == _HOME:
                assert skills.count("home_arm") == 1 and set(skills) <= observation_skills | {
                    "home_arm"
                }
            else:
                assert "scan_workspace" in skills and set(skills) <= observation_skills
            assert app.motion.metrics()["g4"]["completed_resubmissions"] == 0
            print(
                json.dumps(
                    {
                        "指令": command,
                        "墙钟秒": round(monotonic() - started, 3),
                        **event.payload,
                    },
                    ensure_ascii=False,
                )
            )
        assert isinstance(app.driver, EnvAdapterDriver)
        verdict = app.driver._finish_benchmark_episode()
        assert verdict.physical_success and not verdict.safety_violation
        print(
            json.dumps(
                {"离线物理成功": verdict.physical_success, **verdict.native_metrics},
                ensure_ascii=False,
            )
        )
    finally:
        app.stop()
