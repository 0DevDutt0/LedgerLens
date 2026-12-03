import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
# The sealed location's name is checked for every file under src, scripts and tests by
# tests/phase01/test_locked_test.py, so this module checks only the manifest name.
SEALED_TERMS = ("locked_test",)
PHASE02_FILES = [
    REPO / "scripts" / "run_baseline.py",
    REPO / "scripts" / "run_ablation.py",
    REPO / "src" / "ledgerlens" / "pipeline.py",
    *[p for pkg in ("ingest", "ocr", "classify", "extract", "eval") for p in (REPO / "src" / "ledgerlens" / pkg).rglob("*.py")],
]


def test_phase02_code_never_references_the_sealed_location():
    for path in PHASE02_FILES:
        text = path.read_text(encoding="utf-8")
        assert not any(term in text for term in SEALED_TERMS), path


def test_baseline_refuses_non_validation_splits():
    script = REPO / "scripts" / "run_baseline.py"
    assert script.exists(), "run_baseline.py is missing"
    result = subprocess.run(
        [sys.executable, str(script), "--dataset", "synthetic", "--route", "native", "--split", "calibration"],
        capture_output=True,
        cwd=REPO,
    )
    assert result.returncode == 2
