from bigsmall_harness.envs.generalized.contact_rich import ContactRichProtocolSuite


def test_contact_rich_five_seed_protocols() -> None:
    suite = ContactRichProtocolSuite()
    for scene_id in ("S-E1", "S-E2", "S-E3"):
        results = [suite.run(scene_id, seed) for seed in range(5)]  # type: ignore[arg-type]
        assert all(result.success for result in results), (scene_id, results)
        assert all(result.force_peak_n <= suite.force_limit_n for result in results)
        assert all(result.residual_m <= 0.004 for result in results)
