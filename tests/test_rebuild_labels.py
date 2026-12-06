"""Label rebuild: official-class mapping, decisions, and propagation of decisions to augmented copies."""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_tools"))
cv2 = pytest.importorskip("cv2")
import rebuild_from_official as rb  # noqa: E402


def _dataset(tmp_path):
    rng = np.random.default_rng(0)
    src = np.zeros((240, 240, 3), np.uint8)  # a scene with large structures (like a road image), not pure noise
    for _ in range(25):
        c = tuple(int(v) for v in rng.integers(0, 240, 2))
        cv2.circle(src, c, int(rng.integers(8, 40)), tuple(int(v) for v in rng.integers(40, 255, 3)), -1)
    src = cv2.GaussianBlur(src, (9, 9), 0)
    M = np.float32([[1, 0, 12], [0, 1, -8]])  # augmented copy = translated source
    aug = cv2.warpAffine(src, M, (240, 240), borderMode=cv2.BORDER_REFLECT)
    for split, stem, im in (("train", "India_000001", src), ("train", "India_000001_aug1", aug), ("test", "India_000002", src)):
        d = tmp_path / "root" / split / "images"
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{stem}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 98])
    pothole, crack = (0.5, 0.5, 0.2, 0.1), (0.3, 0.7, 0.1, 0.3)
    shift = (0.5 + 12 / 240, 0.5 - 8 / 240, 0.2, 0.1)
    labels = {("train", "India_000001"): rb.fmt([[3, pothole], [0, crack]]),
              ("train", "India_000001_aug1"): rb.fmt([[3, shift], [0, (0.3 + 12 / 240, 0.7 - 8 / 240, 0.1, 0.3)]]),
              ("test", "India_000002"): rb.fmt([[3, pothole]])}
    dec = tmp_path / "dec.csv"
    dec.write_text("split,image,class,xc,yc,w,h,action,new_class,case_id,source,reason\n"
                   "train,India_000001,D40,0.5,0.5,0.2,0.1,drop,,c1,test,paint\n"
                   "train,India_000001,D00,0.3,0.7,0.1,0.3,relabel,D10,c2,test,orientation\n"
                   "test,India_000002,D40,0.5,0.5,0.2,0.1,drop,,c3,test,paint\n")
    return tmp_path / "root", labels, dec


def test_decisions_reach_augmented_copies_and_spare_test(tmp_path):
    root, labels, dec = _dataset(tmp_path)
    out = tmp_path / "out"
    rb.write_dataset(root, out, labels, str(dec), {"train", "val"})
    for stem in ("India_000001", "India_000001_aug1"):
        got = rb.parse((out / "train" / "labels" / f"{stem}.txt").read_text())
        assert [c for c, _ in got] == [1], stem          # pothole dropped, crack relabelled D00 -> D10
    assert rb.parse((out / "test" / "labels" / "India_000002.txt").read_text())[0][0] == 3  # test untouched
    assert "path: " + str(out.resolve()) in (out / "data.yaml").read_text()


def test_apply_from_zip_and_relabelled_test(tmp_path):
    root, labels, dec = _dataset(tmp_path)
    z = tmp_path / "labels.zip"
    with zipfile.ZipFile(z, "w") as f:
        for (split, stem), t in labels.items():
            f.writestr(f"{split}/labels/{stem}.txt", t)
    import argparse

    rb.cmd_apply(argparse.Namespace(labels_zip=str(z), root=str(root), out=str(tmp_path / "o"), decisions=str(dec),
                                    decision_splits="train,val,test", copy_images=False))
    assert (tmp_path / "o" / "test" / "labels" / "India_000002.txt").read_text() == ""


def test_read_xml_and_mapping(tmp_path):
    x = tmp_path / "India_000003.xml"
    x.write_text("<annotation><size><width>720</width><height>720</height></size>"
                 "<object><name>D40</name><bndbox><xmin>100</xmin><ymin>200</ymin><xmax>172</xmax><ymax>236</ymax></bndbox></object>"
                 "<object><name>D44</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object>"
                 "</annotation>")
    objs = rb.read_xml(x)
    assert [n for n, _ in objs] == ["D40", "D44"]
    assert rb.KEEP.get("D44") is None and rb.KEEP["D40"] == 3
    assert np.allclose(objs[0][1], (136 / 720, 218 / 720, 72 / 720, 36 / 720))


def test_labels_zip_or_kaggle_unpacked_folder(tmp_path):
    # Kaggle unpacks india_labels_v2_official.zip into a folder india_labels_v2_official/: both must give the same labels
    real = Path(__file__).resolve().parents[1] / "data_tools" / "fixed_labels" / "india_labels_v2_official.zip"
    from_repo = rb.read_labels(real)        # on Kaggle the repository copy holds only the unpacked folder
    assert len(from_repo) == 7794
    if real.exists():
        with zipfile.ZipFile(real) as z:
            z.extractall(tmp_path / "india_labels_v2_official")
        from_dir = rb.read_labels(tmp_path / "india_labels_v2_official.zip")   # the .zip itself is missing
        assert from_dir == from_repo
