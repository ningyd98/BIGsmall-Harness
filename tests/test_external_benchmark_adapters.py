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


def test_maniskill_rgbd_pd_zero_gt_deprojection() -> None:
    from bigsmall_harness.skills.maniskill_rgbd_pd import ManiSkillRGBDPDPolicy

    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    rgb[14:18, 14:18, 0] = 220
    depth_m = np.full((32, 32), 0.5, dtype=np.float32)

    class DepthFakeEnv(FakeManiSkillEnv):
        def __init__(self, task_id, seed, camera_size):
            super().__init__(task_id, seed, camera_size)
            self.observation = {
                "rgb": rgb,
                "depth_m": depth_m,
                "intrinsics": (32.0, 32.0, 16.0, 16.0),
                "camera_to_world": tuple(np.eye(4).reshape(-1).tolist()),
                "task_goal_xyz_m": [0.05, 0.0, 0.2],
                "sim_time_s": 0.0,
                "tcp_pose": (0.0, 0.0, 0.3, 0.0, 0.0, 0.0),
                "gripper_open": True,
            }

    adapter = ManiSkillBenchmarkAdapter(env_factory=DepthFakeEnv, camera_size=32)
    obs = adapter.start_episode(task_id="PickCube-v1", seed=0, episode_id="m-rgbd")
    policy = ManiSkillRGBDPDPolicy()
    act = policy.propose(obs)
    assert policy.red_pixels == 16
    assert policy.cube_est is not None
    assert act.kind == "directional_delta"
    assert act.delta_pose is not None
