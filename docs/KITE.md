# KITE: committee Knowledge Into a Tiny dEtector

KITE is the next step after GRANITE. It trains **one** lightweight detector (a plain YOLO26n: 2.4 M parameters,
one pass per image) to copy what the committee of detectors sees. Nothing is added to the model at inference time:
the teachers are used only while training.

* Code: `scripts/kite_yolo.py` (losses, the committee distillation model, the trainer, the launcher),
  `scripts/kite_worker.py` (the training process; on two GPUs it starts `torchrun`).
* Notebook: `kaggle/KITE_small_damage.ipynb` (made by `kaggle/make_notebook_kite.py`).
* Tests: `tests/test_kite_yolo.py` (20 tests).

## 1. Where the project stands (GRANITE notebook, seed 0, test split, original labels)

| setting | detectors per image | AP50 | AP50 small |
|---|---|---|---|
| YOLO26n, one pass | 1 | 0.456 | 0.346 |
| CLEAR final (YOLO committee) | 7 | 0.549 | 0.445 |
| HYDRA final (7 YOLO + RF-DETR) | 8 | 0.573 | 0.468 |
| GRANITE final (+ RF-DETR 896 px, st_v11 left out) | 8 | 0.580 | 0.459 |

GRANITE vs HYDRA (paired bootstrap): +0.7 AP50 [−0.4, +1.7]. This is not a real gain.

## 2. Why the results stopped rising

1. **The committee is saturated.** The first transformer member added +2.4 AP50. The second (896 px) added +0.7,
   which is inside the noise.
2. **Resolution is not the limit.** RF-DETR at 896 px scored lower than at 640 px (0.492 vs 0.502). YOLO26n at
   1024 px scored lower on small damage than at 736 px (0.294 vs 0.345).
3. **Model size is not the limit.** YOLO26s scored like YOLO26n (0.450 vs 0.455).
4. **The noise is as large as the gains.** The 896 px transformer trained on more data (train + validation) scored
   lower than the one trained on train only (0.470 vs 0.492).
5. **The labels set a ceiling.** Two near-identical photos of the same spot, labelled separately, agree at box F1
   0.54. GRANITE already reaches F1 0.577.
6. **There are few small test boxes** (about 315). A small-AP50 difference must be 3–4 points before the bootstrap
   can show it is real.
7. **The last GRANITE run used `GPUS = 1`**, so only one of the two T4s trained.

What has worked: committees, the mirror-image view, pseudo-labels on unlabelled photos, retraining on train +
validation. What has not: new layers (LiNT, P2 head, GAM, CrossConv), zoom crops, higher resolution, bigger models,
more committee members.

## 3. The method

The student is a YOLO26n. During training only, four frozen teachers run on every batch: base_736, st_n (YOLO26n)
and v11_736, st_v11 (YOLO11n). They share the student's anchor grid (strides 8 / 16 / 32), so their outputs line up
anchor by anchor. The student learns from the committee's **average**:

1. **Dense score distillation** (`kd_cls`). At every anchor and class, a Bernoulli KL divergence pulls the student's
   probability towards the teachers' mean probability. It is weighted by the teachers' confidence and divided by the
   total weight, so its size does not depend on the image.
2. **Box distillation** (`kd_box`). Where the committee is confident (max probability > 0.3), the student's box is
   pulled towards the teachers' confidence-weighted mean box, with a GIoU loss.
3. **Feature distillation** (`kd_feat`). For each teacher, a 1×1 projector maps the student's neck features onto the
   teacher's. This uses Ultralytics' own distillation loss, averaged over the four teachers.
4. **Small-damage emphasis.** Anchors whose committee box covers under 1 % of the image, and that the committee sees
   (probability > 0.05), get twice the weight in all three losses.

The student also trains on the 1,959 unlabelled photos with STRATA's pseudo-labels (like the student st_n), so the
teachers also teach on images nobody labelled.

Weights (from `KD` in the notebook): feature 6.0 (Ultralytics' default), score 1.0, box 2.5, small emphasis
alpha 1.0.

How it plugs into Ultralytics 8.4.223: Ultralytics already has a distillation path (`distill_model`, `dis`). KITE
replaces its `DistillationModel` class with `CommitteeDistillationModel`, so Ultralytics' own code builds the
committee, keeps it out of the EMA and of `best.pt`, and rebuilds it when a run resumes. The saved `best.pt` is a
plain YOLO26n.

## 4. Runs

| run | what it is | why |
|---|---|---|
| `kite` | KITE, 4 teachers, train + pool | the method |
| `kite_tv` | the same on train + validation (+ pool), teachers retrained the same way | the final model |
| `kite_1t` | one teacher (st_n) | committee vs one teacher |
| `kite_nosmall` | no small-damage emphasis | does it help small damage? |
| `kd_ultra` | Ultralytics' own distillation from YOLO26s | the standard method |

Table 3 of the notebook runs a paired bootstrap for each question (KITE vs YOLO26n, vs the same student without
distillation, vs one teacher, vs Ultralytics' distillation, small-damage emphasis, KITE final vs GRANITE final).

**Honest expectation:** +1 to +4 AP50 over YOLO26n at the same cost (about 0.48–0.51), still below the 8-detector
committee (0.58). The paper's claim is "how much of the committee one small detector keeps", measured with
bootstrap intervals, not a fixed number.

## 5. Running it on Kaggle

1. Settings > Accelerator > **GPU T4 x2**; Internet on; the `HF_TOKEN` secret (write access) switched on.
2. The STRATA and CLEAR notebooks must have finished (KITE reads `rdd-india-strata-yolo` and `rdd-india-clear-yolo`,
   and the HYDRA / GRANITE repos for the comparison rows; it never changes them).
3. Leave **`GPUS = "auto"`**. With two GPUs, each run trains on both at once (`torchrun`, each GPU takes half of every
   batch of 32). The recipe is the same on one or two GPUs, so a run can move between them across sessions.
4. **Save & Run All.** Results and checkpoints go to the private repo `rdd-india-kite`. A run's checkpoint is pushed
   at most every `SYNC_MINUTES` (15) and always before the session limit. The notebook stops itself before Kaggle's
   12 hours.
5. When a session ends (time limit, lost connection, or Stop), **Run All again** in the same or a new session.
   Finished steps are read back; a half-trained run continues from its last finished epoch.
6. Time (estimate; the log prints the measured minutes per epoch): about 2.5–3.5 h per run on T4 x2. `kite` +
   `kite_tv` fit in one session (about 6 h); the three ablations need a second one. `ABLATIONS = []` skips them.

## 6. What was checked here (CPU, no GPU)

* `tests/test_kite_yolo.py`: 20 tests pass. They check each loss against its definition and against Ultralytics'
  own functions (box decoding vs the head at inference for YOLO26n and YOLO11n, GIoU vs `bbox_iou`, the feature loss
  vs `DistillationModel.loss_sl2`), gradients, that the EMA and `best.pt` hold only the student, the resume rebuild,
  the session-limit stop, and the launcher (finish, session limit, failure, no token written to disk).
* The full test suite: 189 passed.
* The whole notebook was run on the CPU with a fake Hugging Face hub, tiny images (64 px) and two processes standing
  in for the two GPUs (gloo instead of NCCL):
  1. Session 1, two processes: `kite` stopped itself after epoch 18 of 30 to stay inside the session limit; the
     checkpoint was on the hub.
  2. Session 2, a new machine, one process: `kite` resumed from epoch 19, then every other run, the comparisons and
     the tables finished ("ALL DONE").
  3. Session 3, a new machine: everything was read back from the hub; nothing was trained or computed again.

These checks show the code runs, stops and resumes correctly. They say **nothing about accuracy**: only the
Kaggle run on the real data can show whether KITE beats YOLO26n.

## 7. Sources

* Hinton, Vinyals, Dean (2015), [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531).
* Allen-Zhu, Li (2023), [Towards Understanding Ensemble, Knowledge Distillation and Self-Distillation in Deep
  Learning](https://arxiv.org/abs/2012.09816).
* Zheng et al. (2022), [Localization Distillation for Dense Object Detection](https://arxiv.org/abs/2102.12252).
* Li et al. (2020), [Generalized Focal Loss](https://arxiv.org/abs/2006.04388).
* Xie et al. (2020), [Self-training with Noisy Student improves ImageNet
  classification](https://arxiv.org/abs/1911.04252).
* Arya et al. (2022), [RDD2022: A multi-national image dataset for automatic Road Damage
  Detection](https://arxiv.org/abs/2209.08538).
* [Ultralytics YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/).
