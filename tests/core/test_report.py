"""Report cards follow one published format."""

import json
from pathlib import Path

import pytest
import torch

from flow3d.core.report import SCHEMA, check_report, write_report
from flow3d.core.runs import RunFolder
from flow3d.core.settings import from_dict

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "specs/001-3d-latent-curriculum/contracts/report-card.schema.json"


def write(tmp_path, **changes):
    run = RunFolder.create(from_dict({"run": {"seed": 0, "name": "r"}}), tmp_path)
    one = {"mean": 0.9, "low": 0.8, "high": 1.0}
    values = {
        "model": "custom",
        "card": "formula-shapes",
        "device": torch.device("cpu"),
        "autoencoder": {
            "fscore_2pct": one,
            "chamfer": one,
            "normal_error_deg": one,
            "objects": 4,
        },
        "generator": {"samples": 4, "coverage": one, "nearest_train_fscore": one},
        "mesh": {"valid_file_rate": 1.0, "clean_closed_rate": 1.0, "median_faces": 100},
        "speed": {"seconds_per_asset": 0.1, "sampling_steps": 25, "peak_memory_gb": 1.0},
        "images": ["images/samples.png"],
        **changes,
    }
    return run, write_report(run, **values)


def test_both_copies_of_the_format_match():
    assert SCHEMA.read_text(encoding="utf-8") == CONTRACT.read_text(encoding="utf-8")


def test_report_is_saved_and_valid(tmp_path):
    run, report = write(tmp_path)
    saved = json.loads((run.path / "report.json").read_text(encoding="utf-8"))
    assert saved == report
    check_report(saved)
    assert saved["settings_sha256"] == run.settings.sha256()


def test_report_names_the_field_that_is_wrong(tmp_path):
    bad = {"valid_file_rate": 2.0, "clean_closed_rate": 1.0, "median_faces": 100}
    with pytest.raises(ValueError, match="mesh.valid_file_rate"):
        write(tmp_path, mesh=bad)


def test_report_does_not_name_the_owner(tmp_path):
    _, report = write(tmp_path)
    assert str(Path.home()) not in json.dumps(report)
