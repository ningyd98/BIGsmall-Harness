from bigsmall_harness.envs.generalized.contact_mujoco import ContactMujocoSuite


def test_mujoco_contact_scenes_five_seeds() -> None:
    suite = ContactMujocoSuite()
    for scene in ("S-E1", "S-E2", "S-E3"):
        results = [suite.run(scene, seed) for seed in range(5)]  # type: ignore[arg-type]
        assert all(result.success for result in results), (scene, results)
