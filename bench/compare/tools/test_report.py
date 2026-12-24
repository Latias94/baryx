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

    def test_invalid_timing(self):
        with self.assertRaises(ValueError):
            render([row("physx", value=float("nan"))])
