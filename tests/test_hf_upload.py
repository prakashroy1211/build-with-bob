"""Checkpoint backup: throttled to one commit per interval, always at the end of training."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("ultralytics")
hf = pytest.importorskip("huggingface_hub")
from ultralytics.models.yolo.detect import DetectionTrainer  # noqa: E402

from lint_yolo import train as lt  # noqa: E402


class FakeApi:
    commits = []

    def __init__(self, token=None):
        pass

    def create_commit(self, repo_id, repo_type, operations, commit_message):
        FakeApi.commits.append(([op.path_in_repo for op in operations], commit_message))


def _trainer(tmp_path):
    t = object.__new__(lt.LiNTTrainer)
    t.save_dir = tmp_path / "runs_v2" / "exp"
    w = t.save_dir / "weights"
    w.mkdir(parents=True)
    t.last, t.best = w / "last.pt", w / "best.pt"
    t.last.write_bytes(b"l")
    t.best.write_bytes(b"b")
    t.epoch, t.stop = 0, False
    return t


def test_backup_is_throttled_and_final_always_uploads(tmp_path, monkeypatch):
    monkeypatch.setenv("LINT_HF_REPO_ID", "user/repo")
    monkeypatch.setenv("LINT_HF_EVERY_MIN", "20")
    monkeypatch.setattr(DetectionTrainer, "save_model", lambda self: True)
    monkeypatch.setattr(hf, "HfApi", FakeApi)
    FakeApi.commits = []
    t = _trainer(tmp_path)

    assert t.save_model() is True              # first save: backed up
    t.epoch = 1
    t.save_model()                             # within 20 min: skipped
    assert len(FakeApi.commits) == 1
    paths, _ = FakeApi.commits[0]
    assert paths == ["runs_v2/exp/weights/last.pt", "runs_v2/exp/weights/best.pt"]  # one commit, both files

    t.epoch, t.stop = 2, True                  # last save (end of training or early stop): always backed up
    t.save_model()
    assert len(FakeApi.commits) == 2 and FakeApi.commits[1][1].endswith("(final)")


def test_interval_env(monkeypatch):
    monkeypatch.setenv("LINT_HF_EVERY_MIN", "0")
    assert lt.upload_interval_s() == 0
    monkeypatch.setenv("LINT_HF_EVERY_MIN", "x")
    assert lt.upload_interval_s() == 20 * 60
