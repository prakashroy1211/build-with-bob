"""Tests for scripts/yolo_compare.py: size metrics, matching, run status, checkpoint choice, hub mirroring."""
import math
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import yolo_compare as yc  # noqa: E402

NAMES = {0: "crack", 1: "pothole"}


class FakeApi:
    """Stands in for huggingface_hub.HfApi: a repo is a local folder."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.uploads = []

    def list_repo_files(self, repo, repo_type="model"):
        d = self.root / repo
        if not d.exists():
            raise RuntimeError("404 Repository Not Found")
        return [p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()]

    def upload_folder(self, repo_id, repo_type, folder_path, path_in_repo, commit_message):
        dst = self.root / repo_id / path_in_repo
        for p in Path(folder_path).rglob("*"):
            if p.is_file():
                q = dst / p.relative_to(folder_path)
                q.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, q)
        self.uploads.append(commit_message)

    def hf_hub_download(self, repo, filename, repo_type="model", local_dir=None):
        q = Path(local_dir) / filename
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.root / repo / filename, q)
        return str(q)


def items_and_preds():
    """Two 720x720 images: a small crack (20x20 px: COCO small, relative small), a medium pothole (60x60: COCO
    medium, relative small) and a big pothole (300x300: COCO large, relative large)."""
    items = [{"file": "a.jpg", "stem": "a", "W": 720, "H": 720,
              "boxes": [(0, 100, 100, 120, 120), (1, 300, 300, 360, 360)]},
             {"file": "b.jpg", "stem": "b", "W": 720, "H": 720, "boxes": [(1, 200, 200, 500, 500)]}]
    perfect = {"a": [(0, 0.9, [100, 100, 120, 120]), (1, 0.8, [300, 300, 360, 360])],
               "b": [(1, 0.95, [200, 200, 500, 500])]}
    return items, perfect


def test_size_bins():
    assert yc.size_bins((0, 0, 20, 20), 720, 720) == {"coco": "small", "relative": "small"}
    assert yc.size_bins((0, 0, 60, 60), 720, 720) == {"coco": "medium", "relative": "small"}    # 3600 < 5184
    assert yc.size_bins((0, 0, 100, 100), 720, 720) == {"coco": "large", "relative": "medium"}  # 1.9 % of image
    assert yc.size_bins((0, 0, 300, 300), 720, 720) == {"coco": "large", "relative": "large"}


def test_coco_size_metrics_perfect_and_missed_small():
    pytest.importorskip("pycocotools")
    items, perfect = items_and_preds()
    m = yc.coco_size_metrics(items, perfect, NAMES)
    for scheme in ("coco", "relative"):
        assert m[scheme]["all"]["AP"] == pytest.approx(1.0)
    assert m["coco"]["small"]["n_gt"] == 1 and m["coco"]["medium"]["n_gt"] == 1 and m["coco"]["large"]["n_gt"] == 1
    assert m["relative"]["small"]["n_gt"] == 2 and m["relative"]["medium"]["n_gt"] == 0
    assert math.isnan(m["relative"]["medium"]["AP"])   # no objects of that size: undefined, not zero

    missed = {k: [p for p in v if p[0] != 0] for k, v in perfect.items()}   # drop the small crack
    m = yc.coco_size_metrics(items, missed, NAMES)
    assert m["coco"]["small"]["AP"] == pytest.approx(0.0)
    assert m["coco"]["medium"]["AP"] == pytest.approx(1.0)
    assert m["coco"]["large"]["AP"] == pytest.approx(1.0)
    assert m["coco"]["all"]["per_class"]["crack"]["AP"] == pytest.approx(0.0)
    assert m["coco"]["all"]["per_class"]["pothole"]["AP"] == pytest.approx(1.0)
    assert m["relative"]["small"]["AR100"] == pytest.approx(0.5)   # pothole 60x60 found, crack not

    empty = yc.coco_size_metrics(items, {}, NAMES)
    assert empty["coco"]["all"]["AP"] == 0.0 and empty["coco"]["small"]["n_gt"] == 1


def test_match_threshold_and_size_recall():
    items, perfect = items_and_preds()
    preds = {k: list(v) for k, v in perfect.items()}
    preds["a"].append((0, 0.3, [101, 101, 121, 121]))   # duplicate of the crack: a false positive
    preds["a"].append((1, 0.2, [600, 600, 650, 650]))   # nothing there
    dets, gts = yc.match(items, preds)
    assert len(gts) == 3 and sum(d[1] for d in dets) == 3 and len(dets) == 5
    t, f1 = yc.best_f1_threshold(dets, len(gts))
    assert t == pytest.approx(0.8) and f1 == pytest.approx(1.0)
    r = yc.at_threshold(dets, gts, t, NAMES)
    assert (r["TP"], r["FP"], r["FN"]) == (3, 0, 0)
    r = yc.at_threshold(dets, gts, 0.85, NAMES)   # the 0.8 pothole and the 0.9 crack: only the crack is above
    assert r["TP"] == 2 and r["recall_coco_medium"] == 0.0 and r["recall_coco_small"] == 1.0
    assert r["detected_relative_small"] == 1 and r["n_relative_small"] == 2
    assert r["recall_crack"] == 1.0 and r["recall_pothole"] == 0.5
    r = yc.at_threshold(dets, gts, 0.1, NAMES)
    assert (r["TP"], r["FP"]) == (3, 2) and r["P"] == pytest.approx(0.6)


def test_match_needs_same_class():
    items, perfect = items_and_preds()
    wrong = {"a": [(1, 0.9, [100, 100, 120, 120])]}   # right place, wrong class
    dets, gts = yc.match(items, wrong)
    assert dets == [(0.9, False, None)]


def test_checkpoint_state():
    ck = {"epoch": 9, "optimizer": {}, "train_args": {"epochs": 100, "patience": 30}, "stopper": {"best_epoch": 8}}
    assert yc.checkpoint_state(ck, 100) == "resumable"
    assert yc.checkpoint_state({**ck, "epoch": 99}, 100) == "finished"
    assert yc.checkpoint_state({**ck, "epoch": -1}, 100) == "finished"
    assert yc.checkpoint_state({**ck, "optimizer": None}, 100) == "finished"
    assert yc.checkpoint_state({**ck, "epoch": 50, "stopper": {"best_epoch": 20}}, 100) == "finished"   # early stop


def test_run_status(tmp_path):
    rd = tmp_path / "yolo11n_s0"
    assert yc.run_status("yolo11n_s0", rd, set()) == "new"
    assert yc.run_status("yolo11n_s0", rd, {"yolo11n_s0/weights/last.pt"}) == "partial"
    assert yc.run_status("yolo11n_s0", rd, {"yolo11n_s0/train_done.json"}) == "trained"
    (rd / "eval").mkdir(parents=True)
    (rd / "eval" / "metrics.json").write_text("{}")
    assert yc.run_status("yolo11n_s0", rd, set()) == "evaluated"
    assert yc.run_status("other_s0", tmp_path / "other_s0", {"yolo11n_s0/eval/metrics.json"}) == "new"


def test_hubsync_push_download_and_fetch_newer(tmp_path):
    torch = pytest.importorskip("torch")
    api = FakeApi(tmp_path / "hub")
    (tmp_path / "hub" / "me/repo").mkdir(parents=True)
    sync = yc.HubSync(api, "me/repo", tmp_path / "work", every_min=10, log=lambda *a: None)
    run, rd = "yolo11n_s0", tmp_path / "runs" / "yolo11n_s0"
    (rd / "weights").mkdir(parents=True)
    ck = {"epoch": 4, "optimizer": {}, "train_args": {"epochs": 100}}
    torch.save(ck, rd / "weights" / "last.pt")
    torch.save(ck, rd / "weights" / "best.pt")
    (rd / "results.csv").write_text("epoch,time\n1,10\n")
    assert sync.push(rd, run, yc.TRAIN_FILES, "epoch 5", block=True)
    assert {"yolo11n_s0/weights/last.pt", "yolo11n_s0/results.csv"} <= sync.files(refresh=True)
    assert not sync.maybe_push(rd, run, yc.TRAIN_FILES, "too soon")   # pushed less than 10 minutes ago

    # a new session: local copy is gone -> the hub checkpoint is used
    shutil.rmtree(rd)
    sync2 = yc.HubSync(api, "me/repo", tmp_path / "work2", log=lambda *a: None)
    st = yc.run_status(run, rd, sync2.files())
    assert st == "partial"
    yc.fetch_run(sync2, run, rd, st, log=lambda *a: None)
    assert yc.ckpt_epoch(rd / "weights" / "last.pt") == 5 and (rd / "results.csv").exists()

    # local copy is newer than the hub (same session, after an interrupt) -> the local one stays
    torch.save({**ck, "epoch": 7}, rd / "weights" / "last.pt")
    yc.fetch_run(sync2, run, rd, "partial", log=lambda *a: None)
    assert yc.ckpt_epoch(rd / "weights" / "last.pt") == 8


def test_hubsync_missing_repo_and_corrupt_checkpoint(tmp_path):
    api = FakeApi(tmp_path / "hub")
    sync = yc.HubSync(api, "me/none", tmp_path / "work", log=lambda *a: None)
    assert sync.files() == set()
    bad = tmp_path / "last.pt"
    bad.write_bytes(b"half a file")
    pytest.importorskip("torch")
    assert yc.ckpt_epoch(bad) == -1


def test_split_items_and_results_csv(tmp_path):
    PIL = pytest.importorskip("PIL.Image")
    root = tmp_path / "d"
    for sp in ("val",):
        (root / sp / "images").mkdir(parents=True)
        (root / sp / "labels").mkdir(parents=True)
    PIL.new("RGB", (720, 360)).save(root / "val" / "images" / "x.jpg")
    PIL.new("RGB", (720, 360)).save(root / "val" / "images" / "bg.jpg")
    (root / "val" / "labels" / "x.txt").write_text("1 0.5 0.5 0.1 0.2\n")
    (root / "data.yaml").write_text("train: train/images\nval: val/images\ntest: test/images\nnc: 2\n"
                                    "names:\n  0: crack\n  1: pothole\n")
    it = {i["stem"]: i for i in yc.split_items(root / "data.yaml", "val")}
    assert it["bg"]["boxes"] == []
    c, x1, y1, x2, y2 = it["x"]["boxes"][0]
    assert c == 1 and (x1, y1, x2, y2) == pytest.approx((324, 144, 396, 216))

    csvp = tmp_path / "r" / "results.csv"
    assert yc.restore_results_csv({"epoch": [1, 2], "metrics/mAP50-95(B)": [0.1, 0.2], "time": [5.0, 10.0]}, csvp)
    rows = yc.read_results(csvp)
    assert [r["epoch"] for r in rows] == ["1", "2"] and rows[1]["time"] == "10"
    assert not yc.restore_results_csv({"epoch": [3]}, csvp)   # never overwrites


def test_train_seconds_adds_up_sessions():
    rows = [{"epoch": str(e), "time": str(t)} for e, t in ((1, 10), (2, 20), (3, 30), (4, 12), (5, 24))]
    assert yc.train_seconds(rows) == pytest.approx(30 + 24)            # time went down at epoch 4
    rows = [{"epoch": "1", "time": "60"}, {"epoch": "2", "time": "70"}]  # session 2 started at epoch 2, slower
    assert yc.train_seconds(rows, {2}) == pytest.approx(130)
    assert yc.train_seconds([]) == 0


def test_read_results_keeps_last_row_per_epoch(tmp_path):
    p = tmp_path / "results.csv"
    p.write_text("epoch,time\n1,10\n2,20\n2,5\n3,9\n")
    assert [(r["epoch"], r["time"]) for r in yc.read_results(p)] == [("1", "10"), ("2", "5"), ("3", "9")]
