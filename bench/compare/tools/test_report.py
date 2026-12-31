import unittest

from report import render


def row(engine, status="passed", value=1.0, profile="core"):
    return dict(scenario="3D-Stacks-5k", engine=engine, dimension=3, preset="default",
                profile=profile, threads=1, status=status, p50_ms=value, p99_ms=value,
                gate_reason="bad | data")


class TestReport(unittest.TestCase):
    def test_failed_repeat_disqualifies_engine(self):
        text = render([row("baryx", value=0.1), row("baryx", "failed_quality"),
                       row("jolt"), row("box3d", value=2), row("physx", "failed_setup")])
        self.assertIn("**PASS 1.0000 / 1.0000**", text)
        self.assertNotIn("0.1000", text)
        self.assertIn("FAIL_QUALITY", text)
        self.assertIn("FAIL_SETUP", text)
        self.assertIn("bad &#124; data", text)

    def test_profiles_never_compete(self):
        text = render([row("baryx"), row("jolt", profile="quick"), row("box3d", "partial")])
        self.assertNotIn("**", text)
        self.assertIn("PARTIAL", text)
        self.assertIn("MISSING", text)

    def test_presets_never_compete(self):
        text = render([row("baryx"), dict(row("jolt"), preset="matched")])
        self.assertIn("1T / core / default", text)
        self.assertIn("1T / core / matched", text)
        self.assertNotIn("**", text)

    def test_quality_exposes_each_failed_repeat(self):
        failed = row("jolt", "failed_quality", 1.29)
        text = render([dict(failed, p99_ms=1.52, quality=dict(tail_pen_mm=22.4)),
                       dict(failed, p50_ms=4.07, p99_ms=4.81, quality=dict(anchor_rms_mm=42.1)),
                       row("baryx", value=5), row("physx", value=6)])
        self.assertIn("FAIL (1.2900 / 1.5200; pen=22.4mm)", text)
        self.assertIn("FAIL (4.0700 / 4.8100; rms=42.1mm)", text)
        self.assertIn("**PASS 5.0000 / 5.0000**", text)
        self.assertNotIn("**FAIL", text)
        self.assertEqual(text.count("FAIL_QUALITY"), 2)

    def test_failed_query_and_missing_samples(self):
        failed = dict(row("jolt", "failed_quality"), workload="query", quality=dict(mismatches=12))
        text = render([dict(failed, ns_per_query=454.3), dict(failed, ns_per_query=0)])
        self.assertIn("FAIL (454.30; mis=12)", text)
        self.assertIn("FAIL_QUALITY", text.split("## Excluded results")[0])
        self.assertNotIn("**", text)

    def test_resting_bounds(self):
        failed = dict(row("jolt", "failed_quality"), gate_reason="hull outside resting bounds",
                      quality=dict(final_max_height_m=3.2, final_max_speed_mps=2.33))
        self.assertIn("height=3.2m, speed=2.33m/s", render([failed]))

    def test_invalid_timing(self):
        with self.assertRaises(ValueError):
            render([row("physx", value=float("nan"))])
