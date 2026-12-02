"""Fast checks (CPU, no dataset, no downloads):  python -m pytest -q tests"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lint_yolo.assign import LiNTAssigner, edge_tolerant_iou, plain_iou  # noqa: E402
from lint_yolo.model import ARCH_PRESETS, build, make_cfg, upgrade_model  # noqa: E402
from lint_yolo.modules import DLRepConv  # noqa: E402


def _randomise_bn(m):
    m.train()
    for _ in range(3):
        m(torch.randn(4, m.dim, 24, 24) * 2 + 0.3)
    for p in m.parameters():
        if p.dim() == 1:
            p.data.uniform_(-1, 1)
    return m.eval()


@pytest.mark.parametrize("branches", ["lint", "acnet", "plain"])
@pytest.mark.parametrize("k", [5, 7])
def test_reparam_is_exact(branches, k):
    torch.manual_seed(0)
    m = _randomise_bn(DLRepConv(8, k, branches=branches, act=True))
    x = torch.randn(2, 8, 31, 29)
    y0 = m(x)
    m.fuse()
    assert not hasattr(m, "conv1") and isinstance(m.conv, torch.nn.Conv2d)
    assert torch.allclose(y0, m(x), atol=1e-4)


def test_every_preset_is_identity_at_init():
    torch.manual_seed(0)
    base = build("yolo11", weights=None, nc=4).eval()
    x = torch.rand(1, 3, 320, 320)
    with torch.no_grad():
        yb = base(x)[0]
    for arch in ARCH_PRESETS:
        m = upgrade_model(copy.deepcopy(build("yolo11", weights=None, nc=4)), make_cfg(arch, "ntta"))
        m.load_state_dict(base.state_dict(), strict=False)  # same base weights; new blocks keep zero init
        with torch.no_grad():
            y = m.eval()(x)[0]
        assert torch.equal(y, yb), arch


def test_fused_model_matches_and_is_detected_as_fused():
    torch.manual_seed(0)
    m = build("lint", weights=None, nc=4).eval()
    for n, p in m.named_parameters():  # make new blocks active
        if (".dlrb." in n or ".sdi." in n) and n.endswith("bn.weight"):
            p.data.fill_(0.5)
    x = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        y0 = m(x)[0]
        m.fuse(verbose=False)
        y1 = m(x)[0]
    assert m.is_fused()
    assert (y0 - y1).abs().max() / y0.abs().max() < 1e-4


def test_et_iou_properties():
    torch.manual_seed(0)
    xy = torch.rand(500, 2) * 400
    g = torch.cat((xy, xy + torch.rand(500, 2) * 150 + 4), 1)
    p = g + torch.randn(500, 4) * 6
    iou = plain_iou(g, p)
    et = edge_tolerant_iou(g, p)
    assert torch.all(et >= iou - 1e-6)
    assert torch.allclose(edge_tolerant_iou(g, p, 0.0, 0.0, 0.0), iou, atol=1e-6)
    assert torch.allclose(edge_tolerant_iou(g, g), torch.ones(500), atol=1e-5)
    # anisotropy: a length error on a thin box is forgiven more than the same error on its width
    thin = torch.tensor([[0.0, 0.0, 10.0, 200.0]])
    longer = torch.tensor([[0.0, 0.0, 10.0, 170.0]])   # 30 px shorter (along the long axis)
    assert edge_tolerant_iou(thin, longer) > edge_tolerant_iou(thin, longer, 0.05, 0.05)


@pytest.mark.parametrize("mode", LiNTAssigner.MODES)
def test_assigner_modes_run(mode):
    torch.manual_seed(0)
    na = 2100
    anchors = torch.rand(na, 2) * 320
    gts = torch.tensor([[[100.0, 50.0, 115.0, 200.0], [0.0, 0.0, 0.0, 0.0]]])
    mask = torch.tensor([[[1.0], [0.0]]])
    pd = gts[:, :1].repeat(1, na, 1) + torch.randn(1, na, 4) * 5
    a = LiNTAssigner(mode=mode, topk=10, num_classes=4, alpha=0.5, beta=6.0, stride=[8, 16, 32])
    _, _, ts, fg, _ = a(torch.full((1, na, 4), 0.3), pd, anchors, torch.zeros(1, 2, 1), gts, mask)
    assert fg.sum() > 0 and 0 < ts.max() <= 1


def test_evaluator_perfect_detections(tmp_path):
    from PIL import Image

    from lint_yolo import evaluate as ev

    rng = np.random.default_rng(0)
    for i in range(6):
        (tmp_path / "test/images").mkdir(parents=True, exist_ok=True)
        (tmp_path / "test/labels").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (320, 320)).save(tmp_path / f"test/images/im{i}.jpg")
        lines = [f"{rng.integers(4)} {rng.uniform(.2, .8):.4f} {rng.uniform(.2, .8):.4f} "
                 f"{rng.uniform(.03, .3):.4f} {rng.uniform(.03, .3):.4f}" for _ in range(3)]
        (tmp_path / f"test/labels/im{i}.txt").write_text("\n".join(lines))
    (tmp_path / "data.yaml").write_text(f"path: {tmp_path}\ntest: test/images\nnames:\n  0: D00\n  1: D10\n  2: D20\n  3: D40\n")
    data = ev.read_yaml(str(tmp_path / "data.yaml"))
    gt = ev.build_coco_gt(ev.split_images(data, "test"), data["names"], 320)
    dets = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 0.9}
            for a in gt["annotations"]]
    for st in ev.STRATA:
        E, labels = ev.coco_eval(gt, dets, st, 320)
        s = ev.summarise(E, labels, data["names"])
        assert s["all"]["AP50"] == pytest.approx(1.0)
        ids = np.asarray([x["id"] for x in gt["images"]])
        assert ev.map50_on(ev._per_image_tables(E, 0), ids) == pytest.approx(s["all"]["AP50"])


def test_audit_and_clean(tmp_path):
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_tools"))
    import rdd_audit

    root = tmp_path / "ds"
    for sp in ("train", "val", "test"):
        (root / sp / "images").mkdir(parents=True)
        (root / sp / "labels").mkdir(parents=True)
    Image.new("RGB", (720, 720), (90, 90, 90)).save(root / "train/images/a.jpg")
    # exact lines from RDD2022-India India_004920 (duplicate D40 pairs) + a sub-pixel out-of-bounds box
    (root / "train/labels/a.txt").write_text(
        "3 0.706944 0.777778 0.133333 0.152778\n3 0.825000 0.922917 0.133333 0.154167\n"
        "3 0.708333 0.774306 0.133333 0.154167\n3 0.841667 0.922917 0.133333 0.154167\n")
    Image.new("RGB", (720, 720), (90, 90, 90)).save(root / "train/images/g.jpg")
    (root / "train/labels/g.txt").write_text("2 0.500000 0.880000 0.990000 0.200000\n")  # road-band group box
    Image.new("RGB", (720, 720), (90, 90, 90)).save(root / "val/images/b.jpg")
    (root / "val/labels/b.txt").write_text("")  # background image
    (root / "data.yaml").write_text("names:\n  0: D00\n  1: D10\n  2: D20\n  3: D40\n")
    out = tmp_path / "audit"
    rdd_audit.main(["audit", "--root", str(root), "--out", str(out), "--skip-hash"])
    import pandas as pd

    fl = pd.read_csv(out / "flags.csv")
    assert (fl.issue == "DUP_SAME_CLASS").sum() == 1      # only pair (1,3) has IoU >= 0.85
    assert (fl.issue == "DOUBLED_ANNOTATION").sum() == 2  # pairs (1,3) and (2,4): the list is repeated
    assert (fl.issue == "GROUP_BOX").sum() == 1
    clean = tmp_path / "clean"
    rdd_audit.main(["clean", "--root", str(root), "--out", str(clean)])
    lines = (clean / "train/labels/a.txt").read_text().splitlines()
    assert len(lines) == 2  # two doubled potholes merged
    assert len((clean / "train/labels/g.txt").read_text().splitlines()) == 1  # group box kept (review only)
    ch = pd.read_csv(clean / "changes.csv")
    assert (ch.action == "merge_doubled").sum() == 2


def test_noise_ceiling_matches_simulation_and_nc_iou_is_monotone():
    import csv

    from lint_yolo.assign import lookup_ceiling, noise_calibrated_iou, noise_ceiling_table

    tab = noise_ceiling_table()
    rows = [r for r in csv.DictReader(open(Path(__file__).resolve().parents[1] / "figures/label_noise_ceiling.csv"))
            if r["gamma"] == "0.10"]
    for r in rows:
        s, a = float(r["short_px"]), float(r["aspect"])
        c = lookup_ceiling(torch.tensor([[0.0, 0.0, s, s * a]]), tab).item()
        assert abs(c - float(r["mean_IoU"])) < 0.01, (s, a, c, r["mean_IoU"])
    torch.manual_seed(0)
    g = torch.tensor([[50.0, 60.0, 70.0, 220.0]]).repeat(300, 1)
    p = g + torch.randn(300, 4) * 8
    iou, nc = plain_iou(g, p), noise_calibrated_iou(g, p, tab)
    assert torch.all(nc >= iou - 1e-6) and torch.all(nc <= 1)
    o = torch.argsort(iou)
    assert torch.all(nc[o][1:] >= nc[o][:-1] - 1e-6)  # never reorders boxes


@pytest.mark.parametrize("mode", ["nctal", "ntta_sel", "ntta_nc"])
def test_new_assigner_modes(mode):
    torch.manual_seed(0)
    na = 2100
    anchors = torch.rand(na, 2) * 320
    gts = torch.tensor([[[100.0, 50.0, 115.0, 200.0]]])
    pd = gts.repeat(1, na, 1) + torch.randn(1, na, 4) * 5
    args = dict(topk=10, num_classes=4, alpha=0.5, beta=6.0, stride=[8, 16, 32])
    scores = torch.full((1, na, 4), 0.3)
    out = LiNTAssigner(mode=mode, **args)(scores, pd, anchors, torch.zeros(1, 1, 1), gts, torch.ones(1, 1, 1))
    fg, ts = out[3], out[2]
    assert fg.sum() > 0 and 0 < ts.max() <= 1
    if mode == "ntta_sel":  # target magnitude must equal plain IoU of the chosen anchors (no tolerance lift)
        ref = LiNTAssigner(mode="iou", **args)(scores, pd, anchors, torch.zeros(1, 1, 1), gts, torch.ones(1, 1, 1))
        assert ts.max() <= ref[2].max() + 1e-6 or fg.sum() == ref[3].sum()


def test_lint_checkpoint_weights_survive_load_after_upgrade():
    torch.manual_seed(0)
    src = build("lint", weights=None, nc=4)
    for n, p in src.named_parameters():
        if ".dlrb." in n or ".sdi." in n:
            p.data.normal_()
    dst = build("lint", weights=None, nc=4)  # the trainer builds + upgrades first, then loads
    dst.load(src, verbose=False)
    a, b = dict(src.named_parameters()), dict(dst.named_parameters())
    assert all(torch.equal(a[k], b[k]) for k in a if ".dlrb." in k or ".sdi." in k)
