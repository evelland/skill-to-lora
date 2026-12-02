"""Ensure web installs stay lightweight and ML extras support Intel macOS."""
import unittest

try:
    import tomllib
except ImportError:  # Python 3.10 has no tomllib; setuptools validates the TOML at install.
    tomllib = None
from pathlib import Path


@unittest.skipIf(tomllib is None, "tomllib needs Python 3.11+")
class PackagingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as f:
            cls.config = tomllib.load(f)

    def test_web_install_has_no_model_dependencies(self):
        self.assertEqual(self.config["project"]["dependencies"], [])

    def test_teacher_extra_declares_modern_torch(self):
        modern = self.config["project"]["optional-dependencies"]["teacher"]
        self.assertTrue(any(x.startswith("torch>=2.3") for x in modern))

    def test_intel_extra_pins_last_supported_wheel_and_numpy_1(self):
        intel = self.config["project"]["optional-dependencies"]["teacher-intel"]
        self.assertIn("torch==2.2.2", intel)
        self.assertIn("numpy>=1.24,<2", intel)
        self.assertTrue(any(x.startswith("transformers==4.45") for x in intel))


if __name__ == "__main__":
    unittest.main()
