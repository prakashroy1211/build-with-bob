"""Resuming a run that a stopped Kaggle session cut off: which checkpoints can resume, and the per-epoch log."""
import csv
import importlib.util
from pathlib import Path

_p = Path(__file__).resolve().parents[1] / "scripts" / "run_experiment.py"
_spec = importlib.util.spec_from_file_location("run_experiment", _p)
rx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rx)


def _ck(epoch, epochs=150, patience=50, best_epoch=None, optimizer=True):
    return {"epoch": epoch, "optimizer": {} if optimizer else None, "train_args": {"epochs": epochs, "patience": patience},
            "stopper": {"best_epoch": best_epoch if best_epoch is not None else epoch + 1, "best_fitness": 0.3}}


def test_checkpoint_state():
    assert rx.checkpoint_state(_ck(40), 150) == "resumable"                  # cut off after epoch 41
    assert rx.checkpoint_state(_ck(149), 150) == "finished"                  # the last epoch was saved
    assert rx.checkpoint_state(_ck(-1, optimizer=False), 150) == "finished"  # stripped final checkpoint
    assert rx.checkpoint_state(_ck(40, optimizer=False), 150) == "finished"  # no optimizer state: cannot resume
    assert rx.checkpoint_state(_ck(99, best_epoch=50), 150) == "finished"    # early stop: 100 - 50 >= patience
    assert rx.checkpoint_state(_ck(98, best_epoch=50), 150) == "resumable"   # one epoch before the early stop
    assert rx.checkpoint_state(_ck(60, epochs=100, patience=0), 150) == "resumable"   # epochs come from the checkpoint


def test_restore_results_csv(tmp_path):
    tr = {"epoch": [1, 2], "time": [3.5, 9.25], "metrics/mAP50(B)": [0.12, 0.2]}
    out = tmp_path / "r" / "results.csv"
    assert rx.restore_results_csv(tr, out)
    rows = list(csv.DictReader(open(out)))
    assert [float(r["metrics/mAP50(B)"]) for r in rows] == [0.12, 0.2] and rows[1]["epoch"] == "2"
    assert not rx.restore_results_csv({"epoch": [9]}, out)                   # an existing log is never overwritten
    assert not rx.restore_results_csv({}, tmp_path / "x.csv")
