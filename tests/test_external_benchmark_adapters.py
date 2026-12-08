
import numpy as np

from bigsmall_harness.envs.maniskill_adapter import ManiSkillBenchmarkAdapter


class FakeManiSkillEnv:
    def __init__(self, task_id, seed, camera_size):
        self.task_id = task_id
        self.seed = seed
        self.observation = {
            "rgb": np.zeros((camera_size, camera_size, 3), dtype=np.uint8),
            "sim_time_s": 0.0,
            "tcp_pose": (0.1, 0.0, 0.3, 0.0, 0.0, 0.0),
            "gripper_open": True,
        }
        self.done = False

    def reset(self, seed):
        return self.observation

    def step(self, action):
        self.done = True
        return {"accepted": True, "done": True, "observation": self.observation, "sim_time_s": 0.1}

    def evaluate_success(self):
        return True

    def close(self):
        pass


def test_manifest_is_zero_gt_protocol() -> None:
    adapter = ManiSkillBenchmarkAdapter()
    manifest = adapter.manifest()
    assert [task.task_id for task in manifest.tasks] == [
        "PickCube-v1",
        "PushCube-v1",
        "StackCube-v1",
    ]
    serialized = manifest.model_dump_json()
    assert "qpos" not in serialized and "qvel" not in serialized and "xpos" not in serialized


def test_fake_env_end_to_end_contract() -> None:
    adapter = ManiSkillBenchmarkAdapter(env_factory=FakeManiSkillEnv)
    observation = adapter.start_episode(task_id="PickCube-v1", seed=0, episode_id="m1")
    assert observation.episode_id == "m1"
    assert observation.cameras[0].camera_id == "base_rgb"
    feedback = adapter.step(
        type("A", (), {"action_id": "a", "kind": "hold", "hold_duration_s": 0.1})()
    )
    assert feedback.accepted and feedback.done
    assert adapter.evaluate_offline().physical_success


def test_unavailable_runtime_is_explicit() -> None:
    adapter = ManiSkillBenchmarkAdapter()
    if not adapter.available():
        try:
            adapter.start_episode(task_id="PickCube-v1", seed=0, episode_id="x")
        except RuntimeError as exc:
            assert "unavailable" in str(exc)
