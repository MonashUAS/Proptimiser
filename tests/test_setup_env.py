import importlib.util
from pathlib import Path

import pytest


def test_setup_preserves_incomplete_environment(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "tools" / "setup_env.py"
    spec = importlib.util.spec_from_file_location("setup_env", path)
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)
    venv = tmp_path / ".venv"
    venv.mkdir()
    (venv / "user-file").write_text("keep")
    monkeypatch.setattr(setup, "VENV", venv)
    with pytest.raises(RuntimeError, match="not a usable virtual environment"):
        setup.python_in_venv()
    assert (venv / "user-file").read_text() == "keep"
