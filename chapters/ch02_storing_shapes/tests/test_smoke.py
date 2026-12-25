"""The whole lesson runs inside its time limit."""

import importlib.util
import time
from pathlib import Path

import pytest
import run_chapter

CHAPTER = Path(__file__).resolve().parents[1]


@pytest.mark.smoke
def test_lesson(tmp_path):
    start = time.time()
    lesson, _ = run_chapter.run_lesson(CHAPTER, tmp_path)
    assert time.time() - start < 20 * 60  # hosted machines are slower than a laptop
    assert lesson["errors"]["field"][-1] < 0.3 * lesson["errors"]["voxels"][-1]


@pytest.mark.smoke
def test_script(tmp_path):
    from flow3d.core.conventions import l_shape_mesh, read_mesh, write_mesh

    spec = importlib.util.spec_from_file_location("ch02_script", CHAPTER / "script.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    source = write_mesh(tmp_path / "l.glb", l_shape_mesh())
    config = str(CHAPTER / "configs" / "smoke.toml")
    script.main([str(source), str(tmp_path / "back.glb"), "--config", config])
    assert len(read_mesh(tmp_path / "back.glb").faces) > 100
