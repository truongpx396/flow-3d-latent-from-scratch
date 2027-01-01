"""Lessons can write files into the picture folder without making it first."""

from flow3d.core.show import folder


def test_the_picture_folder_exists_as_soon_as_a_lesson_asks_for_it(tmp_path, monkeypatch):
    monkeypatch.setenv("FLOW3D_PICTURES", str(tmp_path / "new" / "pictures"))
    (folder() / "chair.glb").write_bytes(b"any file")
    assert folder() == tmp_path / "new" / "pictures"
