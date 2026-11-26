import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).parents[1]
NOTEBOOK = ROOT / "notebooks" / "demo_colab.ipynb"


def test_demo_notebook_is_valid_and_uses_repo():
    nb = json.loads(NOTEBOOK.read_text())
    assert nb["nbformat"] == 4

    text = "".join("".join(c["source"]) for c in nb["cells"])
    assert "https://github.com/armaanxd/deepfake-detector" in text
    assert "scikit-learn==1.9.1" in text
    assert "share=True" in text

    last_code = [c for c in nb["cells"] if c["cell_type"] == "code"][-1]
    last_src = "".join(last_code["source"])
    assert 'sys.path[:0] = ["app", "src"]' in last_src
    assert "/content/deepfake-detector" in last_src

    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


def test_probe_is_tracked():
    out = subprocess.run(
        ["git", "ls-files", "models/"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert out == "models/probe_B.joblib"
