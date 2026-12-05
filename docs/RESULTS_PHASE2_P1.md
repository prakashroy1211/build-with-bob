# Phase 2, P1: YOLO11n vs LiNT-YOLO on labels v2

Source: the Kaggle notebook `lint-yolo-phase2.ipynb` (December 2026 runs). All numbers are on the official v2
**test** split (1,166 images, 967 objects), 150 epochs, 640 px, 2 × T4, TAL assigner, three seeds per model.

## 1. Results as they stand

| model | seed | P | R | mAP50 | mAP50-95 | AP50 D00 | AP50 D10 | AP50 D20 | AP50 D40 | mean AP50 D00/D20/D40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n | 0 | 0.386 | 0.340 | 0.349 | 0.136 | 0.347 | 0.004 | 0.618 | 0.429 | 0.465 |
| YOLO11n | 1 | 0.380 | 0.315 | 0.338 | 0.131 | 0.336 | 0.018 | 0.582 | 0.416 | 0.445 |
| YOLO11n | 2 | 0.409 | 0.385 | 0.354 | 0.135 | 0.326 | 0.049 | 0.597 | 0.443 | 0.455 |
| **YOLO11n mean** | | **0.392** | **0.347** | **0.347 ± 0.008** | **0.134** | | | | | **0.455** |
| LiNT | 0 | 0.379 | 0.293 | 0.306 | 0.124 | 0.254 | 0.007 | 0.577 | 0.388 | 0.406 |
| LiNT | 1 | 0.370 | 0.341 | 0.325 | 0.134 | 0.307 | 0.003 | 0.569 | 0.421 | 0.432 |
| LiNT | 2 | 0.343 | 0.283 | 0.297 | 0.121 | 0.250 | 0.004 | 0.562 | 0.373 | 0.395 |
| **LiNT mean** | | **0.364** | **0.306** | **0.310 ± 0.014** | **0.126** | | | | | **0.411** |

YOLO11n rows: `results.jsonl` written by `run_experiment.py` (NMS IoU 0.5). LiNT rows: the notebook's own
`model.val()` calls (Ultralytics default NMS IoU 0.7). On the **validation** split the two are close (best val mAP50:
YOLO11n 0.378 / 0.391 / 0.374, LiNT 0.373 / – / 0.368).

These numbers are not yet a fair comparison (section 2), but the conclusion is unlikely to flip: **LiNT (DLRB + SDI)
does not beat YOLO11n.** It is 3.8 points lower on test with the same sign in all three seeds. Do not claim the
architecture as an improvement.

### 1b. Fair re-evaluation (notebook `phase-2-p1-evaluation`, Ultralytics 8.4.227, NMS IoU 0.5, conf 0.001)

| model | seed | P | R | mAP50 | mAP50-95 | test P / R at the val best-F1 threshold |
|---|---:|---:|---:|---:|---:|---|
| YOLO11n | 0 | *0.302* | *0.276* | *0.246* | *0.088* | *wrong file: the epoch-29 copy from Hugging Face* |
| YOLO11n | 1 | 0.380 | 0.315 | 0.339 | 0.133 | 0.54 / 0.39 |
| YOLO11n | 2 | 0.409 | 0.385 | 0.355 | 0.137 | 0.57 / 0.43 |
| LiNT | 0 | 0.372 | 0.306 | 0.324 | 0.125 | 0.57 / 0.39 |
| LiNT | 1 | 0.381 | 0.351 | 0.336 | 0.134 | 0.50 / 0.46 |
| LiNT | 2 | 0.355 | 0.310 | 0.319 | 0.121 | 0.47 / 0.43 |

YOLO11n seeds 1 and 2 reproduce their training-time numbers exactly. With the same NMS setting, LiNT averages
0.327 mAP50, about 2 points below YOLO11n (0.347). Paired bootstrap of LiNT minus YOLO11n (test AP50, 500 draws):
seed 1 +0.2 points (95 % CI −2.5 to +2.4, no difference); seed 2 −4.2 points (CI −6.2 to −2.3, LiNT worse).
Seed 0 still has to be redone with the final checkpoint from `aiswarya9302/lint-yolo-session-backups`,
`phase_P1/P1_session_backup_20261203_145524.zip` → `runs_v2/P1_yolo11_tal_s0/weights/best.pt` (about 5.5 MB because
the optimizer is stripped; its test mAP50 should come out near 0.349).

## 2. Problems in the notebook's comparison (fix before any number goes in the paper)

1. **The YOLO11n seed-0 checkpoint used in the later analysis is the wrong one.** The copy on Hugging Face is the
   epoch-29 `best.pt` (val mAP50 0.259), not the final model (val mAP50 0.378). The per-epoch uploads hit the Hub's
   commit rate limit (HTTP 429, 214 failed uploads in the log) and later the account's private storage limit, so
   the Hub copy stopped updating. The final model is in `P1_session_backup_20261203_145524.zip`
   (`runs_v2/P1_yolo11_tal_s0/weights/best.pt`). Everything computed from `comparison_checkpoints` with
   `YOLO11n_TAL_S0` is invalid. That includes the TP/FP/FN tables, the size tables, and the paired bootstrap
   "LiNT +1.55 pp, 95 % CI [0.34, 2.59]". Its seed-0 difference of +8.9 pp is the undertrained checkpoint.
2. **Different NMS IoU.** YOLO11n was scored with 0.5, LiNT with 0.7.
3. **Different Ultralytics versions.** YOLO11n seed 0 was trained with 8.4.223 (optimizer `auto` resolved to MuSGD).
   The other five runs used 8.4.127. Pin one version for every run in the paper.
4. **The Hugging Face account is out of private storage**, so further checkpoint uploads fail. Fixed in
   `lint_yolo/train.py`: one commit with `last.pt` and `best.pt` every 20 minutes (`LINT_HF_EVERY_MIN`), plus a final
   upload at the end of training with long retries. Before: up to two commits per epoch, and every version stayed in
   the repo history (about 3 GB per run). To free the space, first upload the final YOLO11n seed-0 checkpoint from
   the backup zip. Then delete the old `runs/` folder (Phase A0, trained on the wrong labels). Then squash the
   history:

   ```python
   from huggingface_hub import HfApi
   api = HfApi(token=HF_TOKEN)
   # Removes every old version of every file (cannot be undone); current files stay.
   api.super_squash_history(repo_id="aiswarya9302/lint-yolo-checkpoints", repo_type="model")
   ```

### Re-evaluation cell (all six checkpoints, identical settings)

```python
import sys, subprocess
sys.path.insert(0, REPO_DIR)            # folder that contains lint_yolo/
import lint_yolo                        # registers the LiNT modules so the checkpoints load
from ultralytics import YOLO

DATA = "/kaggle/working/data/clean_v2/data.yaml"
CKPTS = {  # the FINAL best.pt of each run
    "yolo11_s0": "/kaggle/working/P1_session_backup_20261203_145524/runs_v2/P1_yolo11_tal_s0/weights/best.pt",
    "yolo11_s1": ".../runs_v2/P1_yolo11_tal_s1/weights/best.pt",
    "yolo11_s2": ".../runs_v2/P1_yolo11_tal_s2/weights/best.pt",
    "lint_s0":   ".../runs_v2/P1_lint_tal_s0/weights/best.pt",
    "lint_s1":   ".../runs_v2/P1_lint_tal_s1/weights/best.pt",
    "lint_s2":   ".../runs_v2/P1_lint_tal_s2/weights/best.pt",
}
for name, w in CKPTS.items():
    r = YOLO(w).val(data=DATA, split="test", imgsz=640, batch=16, conf=0.001, iou=0.5, device=0,
                    plots=False, verbose=False)
    ap = {r.names[int(c)]: float(a) for c, a in zip(r.box.ap_class_index, r.box.ap50)}
    three = (ap["D00_longitudinal_crack"] + ap["D20_alligator_crack"] + ap["D40_pothole"]) / 3
    print(f"{name:10s} P {r.box.mp:.3f} R {r.box.mr:.3f} mAP50 {r.box.map50:.3f} mAP50-95 {r.box.map:.3f} "
          f"mean(D00,D20,D40) {three:.3f}")
    subprocess.run([sys.executable, "-m", "lint_yolo.evaluate", "run", "--weights", w, "--data", DATA,
                    "--split", "test", "--nms-iou", "0.5", "--out", f"/kaggle/working/eval/{name}.json"],
                   cwd=REPO_DIR, check=True)
# paired bootstrap, one seed pair at a time:
# python -m lint_yolo.evaluate compare --a eval/yolo11_s0.json --b eval/lint_s0.json
```

## 3. What limits the scores

1. **D10 (transverse crack) is almost absent.** There are 150 training boxes and 7 test boxes, and every model
   scores AP50 between 0.003 and 0.049 on it. Because mAP averages the four classes, this alone costs about a quarter of the score:
   YOLO11n gets 0.347 over four classes and 0.455 over D00, D20 and D40. Report the 4-class number (it is the CRDDC
   protocol) and the per-class APs. A 3-class view is acceptable only if it is labelled clearly: either the mean over
   the three classes, or D00 + D10 merged into "linear crack" and retrained.
2. **Small damage is seen but not trusted.** Of the 315 small test objects (< 1 % of the image), YOLO11n found
   103–117 at the operating threshold. Another 131–137 had a correct-class box with IoU ≥ 0.5 but low confidence.
   Only 14–19 were mislocalised and 46–62 had no box at all. More than 40 % of the small objects are a confidence
   problem, not a missing feature. Training-side fixes (assigner, distillation, more data) target this. New blocks
   did not.
3. **Longitudinal cracks (D00) are weak:** YOLO11n AP50 is 0.33–0.35, and recall at the notebook's threshold is 26–34 %.
4. **The data is small.** 5,456 training images, of which only 2,277 contain any damage.

### What is realistic on this dataset

Public results for held-out **India** test data are mostly between about 0.2 and 0.42 mAP50: YOLO11n 0.22
(cross-country study), YOLO26 trained on all RDD2022 countries 0.42, other India projects 0.30–0.40 (some on validation). YOLO11n here
(0.347) is in that range. The numbers come from different splits and setups, so they are a rough guide, not a
benchmark. Precision and recall near 0.9 are not reachable on RDD2022 India with an honest protocol.
Papers that report such numbers usually leak augmented copies or near-duplicate video frames across the splits, or
report the validation set. A real-time system chooses its operating point: pick the threshold on validation for the
precision you need, and report the recall at that threshold together with the PR curve.

## 4. What to run next (in this order)

| step | what | why | Kaggle time, 2 × T4 (estimate) |
|---|---|---|---|
| 0 | re-evaluate the six checkpoints (cell above); free Hugging Face storage | numbers you can publish | < 1 h |
| 1 | `P6`: pretrain YOLO11n on the other RDD2022 countries (or RDD2020 Japan + Czech when nothing is attached), 40 epochs, fine-tune on India, seeds 0-2 | more training data for every class, including D10 and small damage; the largest expected gain | about 4-5 h + 3 × 2.2 h |
| 2 | `P5a` + `P5b`: teacher YOLO11m, then distil into YOLO11n | the student keeps nano speed | about 4 h + 3 × 2.5 h |
| 3 | `P3`: NC-TAL / NT-TAL assigners on YOLO11n | targets the "seen but not trusted" failure, no inference cost | 2.2 h per run |
| 4 | YOLO11s (9.4 M parameters, 21.4 GFLOPs) next to YOLO11n | still real-time on a T4 or Jetson Orin-class device; a bigger model is a reliable gain | 3 × about 3 h |
| 5 | `PC`: combine the steps that helped, three seeds, with a matched baseline | the headline result | |

Pin one Ultralytics version, use the same NMS IoU everywhere (0.5, as `run_experiment.py`), and use the
`results.jsonl` rows written by `run_experiment.py` rather than hand-written evaluation cells.

LiNT's blocks (DLRB, SDI) stay as an ablation (phase `P2`). Keep them in the method only if P2 shows a gain beyond
seed noise. LiNT also builds at the s size (9.60 M parameters, 24.7 GFLOPs, vs 9.41 M / 21.4 for YOLO11s).

## 5. Datasets

* **Keep RDD2022 India as the main benchmark.** It is the public, box-annotated road-damage dataset recorded on
  Indian roads: 7,706 images at 720 × 720 from a vehicle-mounted smartphone, the 4 CRDDC classes. Moving away from
  it would remove "Indian" from the paper.
* **Add other countries for pretraining.** All of them come from the same published release as the India data,
  so the paper cites the same sources:
  * RDD2022: D. Arya et al., "RDD2022: A multi-national image dataset for automatic road damage detection",
    *Geoscience Data Journal* 11(4):846-862, 2024 (arXiv:2209.08538); challenge paper: D. Arya et al.,
    "Crowdsensing-based Road Damage Detection Challenge (CRDDC'2022)", IEEE Big Data 2022, pp. 6378-6386.
  * RDD2020: D. Arya et al., "RDD2020: An annotated image dataset for automatic road damage detection using deep
    learning", *Data in Brief* 36:107133, 2021, doi:10.1016/j.dib.2021.107133.
  * Licence: CC BY-SA 4.0. Same four classes (D00, D10, D20, D40) and Pascal VOC XML boxes as India.

  **Where to get them.** The GitHub repository github.com/sekilab/RoadDamageDetector holds no zip files; its README
  links to zips on Amazon S3, and those links now return "Access Denied" (checked 2026-12-05). Phase `P6` looks
  under `/kaggle/input` and uses, in this order:
  1. *RDD2022 in the official Pascal VOC folders* (`<Country>/train/annotations/xmls`), for example the official
     figshare record (doi:10.6084/m9.figshare.21431547, linked from the RDD2022 paper) uploaded as a Kaggle dataset.
     Run name `pretrain_<arch>__tal__rdd2022_noindia`.
  2. *A YOLO-format re-split of RDD2022*, such as the Kaggle dataset `aliabdelmenam/rdd-2022` (folder
     `RDD_SPLIT/{train,val,test}/{images,labels}`, file names `<Country>_<id>`). It holds the official RDD2022
     training images: its image count per country over the three splits equals the official training set (Japan
     10,506, Czech 2,829, Norway 8,161, United States 4,805, China 4,378, India 7,706). Its class ids are
     0 = D00, 1 = D10, 2 = D20, 4 = D40 and 3 = other marks (white-line blur, manholes, repairs): Czech's per-id box
     counts, scaled from its train split to all its images (983, 397, 182, 192 for ids 0, 1, 2, 4), agree with the
     official Czech XML counts (D00 988, D10 399, D20 161, D40 197) within sampling error, id 3 never occurs in Czech, Norway or United States, and India's id 4
     matches the 3,187 official potholes. `data_tools/rddsplit_to_pretrain.py` keeps ids 0/1/2/4, drops id 3, uses all
     three splits of `P6_COUNTRIES` (default Japan, Czech, Norway, United_States, China_MotorBike), never India, and
     stops if id 3 shows up in Czech, Norway or United States. Run name `pretrain_<arch>__tal__rdd2022split_noindia`.
     In the paper, cite RDD2022 for these images; the Kaggle copy is only a re-packaging of them.
  3. *Nothing attached:* the official RDD2020 `train.zip` (Japan 10,506 images, Czech 2,829 images) is downloaded
     from its Hugging Face copy `ShixuanAn/RDD2020` (cite RDD2020). Run name `pretrain_<arch>__tal__rdd2020_jpcz`.
     Converted Czech alone gives 1,502 training images with 948 D00, 378 D10, 158 D20 and 193 D40 boxes after the
     converter's filtering; its 378 training D10 boxes alone are more than India's 150.

  India is never used for pretraining, so no India image is seen before fine-tuning. China_Drone (top-down) is
  left out. `P6_ARCHS` (default `["yolo11"]`) sets which models are pretrained. Only a pretraining run that finished
  (listed in `results.jsonl`) is used for fine-tuning; a half-finished one is trained again. The pretraining images
  are deleted after pretraining to free disk. The VOC converter reads both layouts (`<Country>/train/annotations/xmls`
  and `<Country>/annotations/xmls`), also one folder deeper, and skips macOS `__MACOSX` / `._` files.

  **Kaggle notes.** Kaggle unpacks every `.zip` inside an uploaded dataset into a folder of the same name; the label
  rebuild reads `india_labels_v2_official/` directly, so nothing has to be re-zipped. The repository copy and the
  RDD2022 copy are found under `/kaggle/input` automatically (`LOCAL_REPO`, `RDD2022_ROOT` override this). With the
  `HF_TOKEN` secret, each finished run's `results.jsonl` row and evaluation files go to `HF_CKPT_REPO`, and a new
  session skips the finished runs, so a phase stopped by the 12-hour limit continues by running the notebook again.
* **Optional external test set:** the "Indian Roads Dataset" on Kaggle (4,000+ Indian road images, YOLO format,
  three classes including potholes and speed-breakers). Use it only to test pothole generalisation, after checking
  its licence and label quality. That has not been checked here.
* Not suitable as the main set: pavement close-up crack datasets (Crack500, CFD, GAPs), drone datasets, and SVRDD
  (street view, but from China via Baidu Maps).

## 6. Paper framing that the evidence supports

1. **Data:** the public `RDD_2022India` / `balanced_augmented` "pothole" class contains no potholes (mostly lane
   markings), and all 3,187 official potholes are missing (`LABEL_FIX_V2.md`). Labels v2 plus a reviewed set, with
   the effect measured in phase `PL`.
2. **Training for small, thin damage at zero inference cost:** noise-calibrated assignment (P3), cross-country
   pretraining (P6), and distillation (P5), evaluated against a matched baseline with three seeds and paired
   bootstrap tests.
3. **Real-time:** FPS and latency of the nano and s models on the target hardware.
