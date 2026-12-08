"""Official RDD2022 India release: audit flags, rectification, grouped split, review sheets, model check."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

PIL = pytest.importorskip("PIL")
np = pytest.importorskip("numpy")
from PIL import Image  # noqa: E402

TOOL = Path(__file__).resolve().parents[1] / "data_tools" / "rdd_official_fix.py"
sys.path.insert(0, str(TOOL.parent))
import rdd_official_fix as rf  # noqa: E402


def _xml(p, stem, objs, W=720, H=720):
    body = "".join(f"<object><name>{n}</name><bndbox><xmin>{b[0]}</xmin><ymin>{b[1]}</ymin><xmax>{b[2]}</xmax>"
                   f"<ymax>{b[3]}</ymax></bndbox><truncated>1</truncated></object>" for n, b in objs)
    p.write_text(f"<annotation><folder>images</folder><filename>{stem}.jpg</filename><size><width>{W}</width>"
                 f"<height>{H}</height><depth>3</depth></size>{body}</annotation>")


def _scene(seed, size=720):
    rng = np.random.default_rng(seed)
    a = np.zeros((size, size, 3), np.uint8)
    a[: size // 2] = rng.integers(120, 255, 3)                       # sky
    a[size // 2:] = rng.integers(40, 120, 3)                         # road
    for _ in range(6):                                               # some structure so frames differ
        x, y = rng.integers(0, size - 120, 2)
        a[y:y + 100, x:x + 100] = rng.integers(0, 255, 3)
    return a


def _dataset(tmp):
    root = tmp / "RDD2022_India_Official" / "India"
    (root / "train" / "images").mkdir(parents=True)
    (root / "train" / "annotations" / "xmls").mkdir(parents=True)
    (root / "test" / "images").mkdir(parents=True)
    ann = {
        "India_000001": [("D40", (100, 500, 200, 600)), ("D20", (102, 502, 200, 600)), ("D00", (300, 400, 340, 700))],
        "India_000002": [("D40", (10, 10, 60, 60)), ("D40", (12, 11, 61, 60))],          # doubled annotation
        "India_000003": [("D0w0", (100, 100, 200, 200)), ("D10", (0, 600, 730, 640))],   # invalid code, outside
        "India_000004": [("D20", (50, 400, 700, 700)), ("D20", (50, 400, 700, 700)), ("D10", (5, 5, 30, 30))],
        "India_000005": [],
        "India_000006": [("D10", (100, 600, 400, 640))],
    }
    for k, (s, objs) in enumerate(ann.items()):
        Image.fromarray(_scene(k)).save(root / "train" / "images" / f"{s}.jpg", quality=95)
        _xml(root / "train" / "annotations" / "xmls" / f"{s}.xml", s, objs)
    near = _scene(5).astype(np.int16) + np.random.default_rng(9).integers(-3, 4, (720, 720, 3))   # near copy of 000006
    Image.fromarray(near.clip(0, 255).astype(np.uint8)).save(root / "test" / "images" / "India_000007.jpg", quality=95)
    im = Image.fromarray(_scene(1))                                                                # EXIF-rotated, no boxes
    ex = im.getexif()
    ex[274] = 6
    im.save(root / "train" / "images" / "India_000005.jpg", exif=ex, quality=95)
    return tmp / "RDD2022_India_Official"


def _run(*args):
    r = subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("off")
    src = _dataset(tmp)
    _run("audit", "--root", src, "--out", tmp / "A", "--workers", 2)
    dec = tmp / "dec.csv"
    dec.write_text("split,image,class,xc,yc,w,h,action,new_class,case_id,source,reason\n"
                   "train,India_000001,D40,0.208333,0.763889,0.138889,0.138889,drop,,C1,test,on a crack\n"
                   "train,India_000006,D10,0.347222,0.861111,0.416667,0.055556,relabel,D00,C2,test,longitudinal\n"
                   "train,India_000001,D00,0.5,0.5,0.01,0.01,drop,,C3,test,no such box\n")
    _run("fix", "--root", src, "--audit", tmp / "A", "--out", tmp / "F", "--decisions", dec, "--fracs", 0.5, 0.25, 0.25)
    return tmp, src


def _flags(tmp):
    return list(csv.DictReader(open(tmp / "A" / "flags.csv")))


def test_audit_flags(built):
    tmp, _ = built
    got = {(f["image"], f["issue"]) for f in _flags(tmp)}
    for want in [("India_000001", "CLASS_CONFLICT"), ("India_000002", "DOUBLED_ANNOTATION"),
                 ("India_000003", "INVALID_CLASS"), ("India_000003", "OUT_OF_BOUNDS"),
                 ("India_000004", "EXACT_DUPLICATE_BOX"), ("India_000004", "GROUP_BOX"),
                 ("India_000005", "EXIF_ROTATED")]:
        assert want in got, want
    nd = list(csv.DictReader(open(tmp / "A" / "near_duplicates.csv")))
    assert {(r["image_a"], r["image_b"]) for r in nd} == {("India_000007", "India_000006")}


def test_fix(built):
    tmp, _ = built
    F = tmp / "F"
    ch = list(csv.DictReader(open(F / "changes.csv")))
    acts = {(c["image"], c["action"], c["rule"]) for c in ch}
    assert ("India_000001", "drop", "test") in acts                       # reviewed decision (normalised box)
    assert ("India_000006", "relabel", "test") in acts
    assert ("India_000001", "unmatched_decision", "test") in acts         # reported, nothing changed
    assert ("India_000002", "merge", "doubled_annotation") in acts
    assert ("India_000003", "drop", "invalid_class") in acts and ("India_000003", "clip", "out_of_bounds") in acts
    assert ("India_000004", "drop", "exact_duplicate") in acts
    assert ("India_000005", "rotate_pixels", "exif_rotated") in acts
    v = rf.read_voc(F / "voc" / "train" / "annotations" / "xmls" / "India_000001.xml")
    assert sorted(o["name"] for o in v["objects"]) == ["D00", "D20"]
    assert all(o["extra"].get("truncated") == "1" for o in v["objects"])  # official fields kept
    v3 = rf.read_voc(F / "voc" / "train" / "annotations" / "xmls" / "India_000003.xml")
    assert [o["box"] for o in v3["objects"]] == [[0, 600, 720, 640]]
    with Image.open(F / "voc" / "train" / "images" / "India_000005.jpg") as im:
        assert (im.getexif().get(274) or 1) == 1
    split = {r["image"]: r["split"] for r in csv.DictReader(open(F / "split.csv"))}
    assert len(split) == 6 and set(split.values()) <= {"train", "val", "test"}
    lab = (F / "yolo4" / split["India_000006"] / "labels" / "India_000006.txt").read_text().split()
    assert lab[0] == "0"                                                  # relabelled D10 -> D00 (class 0)
    assert (F / "voc" / "test" / "images" / "India_000007.jpg").exists()


def test_split_map_leak_move(built, tmp_path):
    tmp, src = built
    # put the two near-identical train frames into different splits by hand
    pairs = tmp_path / "A"
    import shutil
    shutil.copytree(tmp / "A", pairs)
    with open(pairs / "near_duplicates.csv", "a") as fh:
        fh.write("train,India_000002,train,India_000004,10,0.99\n")
    m = tmp_path / "map.csv"
    m.write_text("image,split\nIndia_000001,train\nIndia_000002,train\nIndia_000003,val\nIndia_000004,test\n"
                 "India_000005,train\nIndia_000006,val\n")
    _run("fix", "--root", src, "--audit", pairs, "--out", tmp_path / "F", "--split-map", m, "--leak-policy", "move")
    split = {r["image"]: r["split"] for r in csv.DictReader(open(tmp_path / "F" / "split.csv"))}
    assert split["India_000004"] == "train" and split["India_000003"] == "val"
    leaks = list(csv.DictReader(open(tmp_path / "F" / "split_leaks.csv")))
    assert [r["image"] for r in leaks] == ["India_000004"]


def test_grouped_split_keeps_groups():
    stems = [f"s{k}" for k in range(40)]
    groups = {s: (s if k >= 10 else "g") for k, s in enumerate(stems)}   # s0..s9 are one group
    labels = {s: ([1] if k % 7 == 0 else [0]) for k, s in enumerate(stems)}
    sp = rf.make_split(stems, groups, labels, (0.6, 0.2, 0.2), seed=3)
    assert len({sp[f"s{k}"] for k in range(10)}) == 1
    assert set(sp.values()) == {"train", "val", "test"}


def test_model_flags():
    gt = {"a": [("D40", [100, 100, 200, 200]), ("D00", [300, 300, 340, 500]), ("D44", [500, 500, 600, 600])]}
    preds = {"a": [("D40", 0.8, [102, 101, 199, 198]),     # matches the pothole
                   ("D20", 0.7, [400, 50, 500, 150]),       # nothing labelled there -> missing label?
                   ("D10", 0.6, [300, 300, 340, 495]),      # labelled D00, predicted D10 -> class?
                   ("D20", 0.9, [505, 505, 600, 600])]}     # on a D44 box: not "missing"
    got = {(r["issue"], r["objects"]) for r in rf.model_flags(gt, preds)}
    assert got == {("MODEL_MISSING", ""), ("MODEL_CLASS", "1")}
    got2 = {r["issue"] for r in rf.model_flags(gt, {"a": []})}
    assert got2 == {"MODEL_FALSE"}


def test_sheets_skip_decided(built, tmp_path):
    tmp, src = built
    dec = tmp_path / "d.csv"
    dec.write_text("image,class,xmin,ymin,xmax,ymax,action\nIndia_000001,D40,100,500,200,600,drop\n")
    out = _run("sheets", "--root", src, "--audit", tmp / "A", "--out", tmp_path / "S", "--decided", dec)
    t = list(csv.DictReader(open(tmp_path / "S" / "review_template.csv")))
    assert all(r["image"] != "India_000001" or r["issue"] != "CLASS_CONFLICT" for r in t)
    assert "GROUP_BOX" in out and any((tmp_path / "S").glob("GROUP_BOX_*.jpg"))
    _run("sheets", "--root", src, "--audit", tmp / "A", "--out", tmp_path / "S2")
    t2 = list(csv.DictReader(open(tmp_path / "S2" / "review_template.csv")))
    assert {r["class"] for r in t2 if r["image"] == "India_000001" and r["issue"] == "CLASS_CONFLICT"} == {"D40", "D20"}


def test_filled_template_roundtrip(built, tmp_path):
    """A filled review_template.csv (pixel boxes) drives add, adjust and relabel; answered suggestions are not re-asked."""
    tmp, src = built
    filled = tmp_path / "filled.csv"
    filled.write_text(
        "case_id,issue,image,class,xmin,ymin,xmax,ymax,action,new_class,new_xmin,new_ymin,new_xmax,new_ymax,reason\n"
        "MOD1,MODEL_MISSING,India_000005,D40,300,500,380,560,add,,,,,,pothole the labeller missed\n"
        "PAI1,PAINT_IN_POTHOLE,India_000006,D10,100,600,400,640,adjust,,120,600,380,640,tighter\n"
        "CLA1,CLASS_CONFLICT,India_000004,D10,5,5,30,30,relabel,D00,,,,,longitudinal\n"
        "MOD2,MODEL_MISSING,India_000002,D20,0,0,0,0,add,,,,,,zero-size: refused\n")
    _run("fix", "--root", src, "--audit", tmp / "A", "--out", tmp_path / "F", "--decisions", filled)
    acts = {(c["image"], c["action"]) for c in csv.DictReader(open(tmp_path / "F" / "changes.csv"))}
    assert {("India_000005", "add"), ("India_000006", "adjust"), ("India_000004", "relabel"),
            ("India_000002", "unknown_action")} <= acts
    xml = tmp_path / "F" / "voc" / "train" / "annotations" / "xmls"
    assert [(o["name"], o["box"]) for o in rf.read_voc(xml / "India_000005.xml")["objects"]] == [("D40", [300, 500, 380, 560])]
    assert [o["box"] for o in rf.read_voc(xml / "India_000006.xml")["objects"]] == [[120, 600, 380, 640]]
    assert "D00" in {o["name"] for o in rf.read_voc(xml / "India_000004.xml")["objects"]}
    # a model suggestion that was answered is not asked again
    mf = tmp_path / "mf.csv"
    mf.write_text("split,image,issue,objects,detail,pred\n"
                  'train,India_000005,MODEL_MISSING,,D40 conf 0.80,"[[""D40 0.80"", [300, 500, 380, 560]]]"\n'
                  'train,India_000006,MODEL_MISSING,,D40 conf 0.70,"[[""D40 0.70"", [400, 300, 500, 380]]]"\n')
    _run("sheets", "--root", src, "--audit", tmp / "A", "--out", tmp_path / "S", "--extra-flags", mf,
         "--decided", filled, "--issues", "MODEL_MISSING")
    t = list(csv.DictReader(open(tmp_path / "S" / "review_template.csv")))
    assert [r["image"] for r in t] == ["India_000006"] and "new_xmin" in t[0]
