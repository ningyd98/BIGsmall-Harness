"""Verify Exp 12 pairing and synchronous local image requests without live inference."""

from __future__ import annotations

import base64
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from bigsmall_harness.evaluation.runner import HarnessEvalRunner, _build_planner, load_eval_matrix
from bigsmall_harness.schemas import CameraFramePayload, ObservationPayload
from bigsmall_harness.schemas.scene_spec import EVERYDAY_SCENE_IDS

ROOT = Path(__file__).parent.parent
MATRICES = ROOT / "configs/matrices"
MODEL = "qwen3-vl-candidate:4b-instruct"


@pytest.mark.parametrize("kind", ["local", "cloud"])
def test_exp12_has_exact_unique_pairs(kind: str, tmp_path: Path) -> None:
    from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter

    matrix, presets = load_eval_matrix(MATRICES / f"exp12_everyday_{kind}.yaml")
    assert matrix.tasks == EVERYDAY_SCENE_IDS and matrix.transport == "inprocess"
    cases = HarnessEvalRunner(results_root=tmp_path, transport=matrix.transport).plan_cases(
        benchmark=matrix.benchmark,
        presets=presets,
        task_filter=set(matrix.tasks),
        seed_filter=set(matrix.seeds),
        tasks_by_agent=matrix.tasks_by_agent,
    )
    expected = {
        task.task_id: set(task.seeds[: 10 if kind == "local" else 8])
        for task in GeneralizedMujocoAdapter().manifest().tasks
        if task.task_id in EVERYDAY_SCENE_IDS
    }
    for preset in presets:
        assert preset.network_rtt_ms == 150 and preset.network_loss_rate == 0.01
        assert preset.clock_domain == "SIM_TIME_V1" and not preset.pause_world_during_thinking
        assert preset.enable_safety_shield
        if kind == "local":
            assert not preset.use_cloud and preset.max_cloud_calls == 0
            assert preset.edge_backend == "ollama" and preset.edge_model == MODEL
            assert preset.edge_base_url == "http://127.0.0.1:11434/v1"
        for scene in matrix.tasks_by_agent.get(preset.agent_id, matrix.tasks):
            assert {
                row.seed
                for row in cases
                if row.agent_id == preset.agent_id and row.task_id == scene
            } == expected[scene]
    assert len(cases) == len({case.case_id for case in cases}) == (300 if kind == "local" else 176)
    configs = {p.agent_id: p.model_dump(exclude={"agent_id", "method"}) for p in presets}
    if kind == "local":
        base = configs["M7_zs_full_local"]
        assert configs["M7_no_ft_shield_local"] == {**base, "enable_ft_shield": False}
        assert configs["M7_no_compliance_local"] == {**base, "enable_compliance": False}
        assert configs["M_edge_local"] == {**base, "moka_overlay": False}
    else:
        assert Counter(c.agent_id for c in cases) == {
            "M7_zs_full": 48,
            "M8_adaptive_router": 48,
            "M1_world_cloud_sync": 48,
            "M7_no_ft_shield": 32,
        }
        assert {c.task_id for c in cases if c.agent_id == "M7_no_ft_shield"} == {
            "S-F1",
            "S-F1b",
            "S-F3",
            "S-F3b",
        }
        assert configs["M1_world_cloud_sync"]["max_cloud_calls"] == 12
        assert configs["M8_adaptive_router"]["max_cloud_calls"] == 1
        assert configs["M8_adaptive_router"]["adaptive_router"]


def test_local_sync_replans_with_new_image_after_uncommitted_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, presets = load_eval_matrix(MATRICES / "exp12_everyday_local.yaml")
    preset = next(p for p in presets if p.agent_id == "M1_world_cloud_sync_local")
    assert not preset.enable_recovery
    planner = _build_planner(preset)
    skills = ("APPROACH_LIP", "APPROACH_LIP", "HINGE_OPEN_ARC")
    images: list[str] = []

    def post(url: str, **kwargs: Any) -> httpx.Response:
        assert url == "http://127.0.0.1:11434/v1/chat/completions"
        assert kwargs["json"]["model"] == MODEL
        parts = kwargs["json"]["messages"][1]["content"]
        skill = skills[len(images)]
        prompt = json.loads(parts[0]["text"])
        assert prompt["mode"] == "next_action_only"
        assert prompt["ordered_remaining_skills"] == [skill]
        images.append(parts[1]["image_url"]["url"])
        step = {
            "skill": skill,
            "params": {"target_angle_deg": 105} if skill.endswith("ARC") else {},
        }
        return httpx.Response(
            200,
            json={
                "model": MODEL,
                "choices": [{"message": {"content": json.dumps({"steps": [step]})}}],
                "usage": {"prompt_tokens": 70, "completion_tokens": 27},
            },
        )

    monkeypatch.setattr(httpx, "post", post)
    for index, skill in enumerate(skills):
        png = io.BytesIO()
        Image.new("RGB", (8, 8), (index * 80, 140, 200)).save(png, format="PNG")
        observation = ObservationPayload(
            observation_id=f"frame-{index}",
            episode_id="exp12",
            step_index=index,
            sim_time_s=float(index),
            wall_time_s=0.0,
            context_hash="ctx",
            metadata={"scene_id": "S-F1"},
            cameras=(
                CameraFramePayload(
                    camera_id="overhead_rgbd",
                    width=8,
                    height=8,
                    rgb_png_base64=base64.b64encode(png.getvalue()).decode("ascii"),
                ),
            ),
        )
        decision = planner.propose(
            instruction="将笔记本盖板翻开到约 105 度。",
            observation=observation,
            history={"completed_steps": [{"skill": "APPROACH_LIP"}] if index == 2 else []},
            step_index=index,
        )
        assert decision.action.skill_name == skill
        assert decision.action.source_observation_id == observation.observation_id
        assert decision.metadata["images_sent_count"] == decision.metadata["edge_model_calls"] == 1
        assert decision.metadata["cloud_model_calls"] == 0
        assert not decision.is_cloud_call
    assert len(set(images)) == 3


def test_case_telemetry_samples_mid_episode_peak(monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import Event

    from bigsmall_harness.evaluation import experiment_runner

    sampled_during_case = Event()
    measurements: list[float] = []

    def sample() -> experiment_runner.Telemetry:
        value = (3.0, 8.0, 4.0)[min(len(measurements), 2)]
        measurements.append(value)
        if len(measurements) >= 2:
            sampled_during_case.set()
        return experiment_runner.Telemetry(value, 6.0, 12.0)

    monkeypatch.setattr(experiment_runner, "sample_telemetry", sample)
    with experiment_runner._CaseTelemetrySampler(0.001) as measurement:
        assert sampled_during_case.wait(timeout=2.0)
    assert measurement.peak.vram_gb == 8.0
    assert measurement.samples >= 3
    assert measurements[-1] == 4.0


def test_default_case_telemetry_uses_only_begin_and_end(monkeypatch: pytest.MonkeyPatch) -> None:
    from bigsmall_harness.evaluation import experiment_runner

    points = iter((2.0, 4.0))
    monkeypatch.setattr(
        experiment_runner,
        "sample_telemetry",
        lambda: experiment_runner.Telemetry(next(points), 6.0, 12.0),
    )
    with experiment_runner._CaseTelemetrySampler(None) as measurement:
        assert measurement.samples == 1
    assert measurement.samples == 2
    assert measurement.peak.vram_gb == 4.0


@pytest.mark.parametrize("matching_manifest", [True, False])
def test_experiment_resume_retains_only_matching_manifest_and_peak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, matching_manifest: bool
) -> None:
    from bigsmall_harness.envs.generalized_mujoco.adapter import GeneralizedMujocoAdapter
    from bigsmall_harness.evaluation import experiment_runner
    from bigsmall_harness.schemas import EpisodeResultV1, ProvenanceRecord

    spec, presets = load_eval_matrix(MATRICES / "exp12_everyday_local.yaml")
    preset = presets[0]
    task = spec.tasks[0]
    seed = spec.seeds[0]
    adapter = GeneralizedMujocoAdapter(**spec.adapter_kwargs)
    manifest = adapter.manifest()
    run_id = "resume"
    case_id = f"{preset.agent_id}__{task}__s{seed}"
    result_path = tmp_path / run_id / "cases" / case_id / "result.json"
    result_path.parent.mkdir(parents=True)
    original = EpisodeResultV1(
        run_id=run_id,
        case_id=case_id,
        benchmark=manifest.benchmark,
        task_id=task,
        seed=seed,
        status="FAILED",
        physical_success=False,
        online_reported_complete=False,
        score=0.0,
        peak_vram_gb=7.0,
        peak_ram_gb=8.0,
        cpu_percent=17.0,
        provenance=ProvenanceRecord(
            benchmark=manifest.benchmark,
            manifest_sha256=manifest.canonical_sha256() if matching_manifest else "old",
            agent_id=preset.agent_id,
            agent_config_sha256=preset.config_sha256(),
            clock_domain=preset.clock_domain,
            transport="inprocess",
            safety_profile=preset.safety_profile,
        ),
    )
    result_path.write_text(original.model_dump_json())
    runs = []

    def execute(_self: Any, **kwargs: Any) -> EpisodeResultV1:
        runs.append(kwargs["case_id"])
        return original.model_copy(update={"provenance": kwargs["provenance"]})

    write_text = Path.write_text

    def forbid_direct_result_write(path: Path, value: str, **kwargs: Any) -> int:
        assert path != result_path, "result was published before an atomic replace"
        return write_text(path, value, **kwargs)

    monkeypatch.setattr(experiment_runner.EmbodiedAgent, "run_episode", execute)
    monkeypatch.setattr(
        experiment_runner, "sample_telemetry", lambda: experiment_runner.Telemetry(3.0, 4.0, 5.0)
    )
    monkeypatch.setattr(Path, "write_text", forbid_direct_result_write)
    output = experiment_runner.ExperimentRunner(
        results_root=tmp_path, adapter_factory=lambda **_: adapter
    ).run(
        experiment="test-resume",
        run_id=run_id,
        presets=(preset,),
        task_ids=(task,),
        seeds_by_task={task: (seed,)},
        budget=experiment_runner.BudgetPolicy(cap_usd=0.0),
    )

    assert output["reused_cases"] == int(matching_manifest)
    assert runs == ([] if matching_manifest else [case_id])
    assert output["telemetry_peak"] == (
        {"peak_vram_gb": 7.0, "peak_ram_gb": 8.0, "cpu_percent": 17.0}
        if matching_manifest
        else {"peak_vram_gb": 3.0, "peak_ram_gb": 4.0, "cpu_percent": 5.0}
    )
    read_back = EpisodeResultV1.model_validate_json(result_path.read_bytes())
    assert read_back.provenance.manifest_sha256 == manifest.canonical_sha256()
