# Proposed label fixes (please verify) — superseded by labels v2

> **Superseded.** This review was made on the old labels, before it was found that their class 3 holds no potholes
> (`LABEL_FIX_V2.md`). Its D40 rows are moot (those boxes are not potholes and are gone in labels v2). Its D20/D00
> drop decisions, the group-box review and the D20 screening were carried into
> `data_tools/audit_results/label_decisions_v2.csv`, keyed by box coordinates. The `DECISIONS` setting described
> below no longer exists; both notebooks apply `label_decisions_v2.csv` by default.

File: `data_tools/audit_results/proposed_label_fixes.csv`. Each row is one box, referenced by its **original**
line number in the label file. The `case_id` matches the numbered panels in
`docs/figures/label_review_cases_1.jpg` … `_5.jpg`. Each panel shows the full image with every box (flagged boxes
are thick) and a close-up.

These proposals were made by Claude from those images. They are suggestions, not ground truth: check each one
before using it, and say in the paper that the labels were reviewed by a person.

## What is proposed

| | train | test | cases |
|---|---|---|---|
| drop: painted lane/edge line labelled as pothole (D40) | 4 | 5 | 1, 4, 5, 6, 8, 9, 10, 15, 16 |
| drop: zebra crossing labelled as damage | 2 | 2 | 18, 29 |
| drop: duplicate box (same defect labelled twice or covered by a full-width box) | 3 | 1 | 20, 21, 22, 28 |
| drop: large "pothole" box over faded tyre tracks | 2 | 0 | 13, 14 |
| relabel D40 → D00: a crack, not a pothole | 2 | 0 | 3, 12 |
| left for you (`action` empty, "unsure") | 9 (+2 val) | 1 | 2, 7, 8 (line 1), 11, 17, 19, 23–27, 30 |

Confidence is given per row (`high` / `medium`). The 113 road-band / group boxes are **not** in this file;
they need a human decision each (`review_decisions_template.csv`, sheets `audit_GROUP_BOX_*`).

## How to use it

1. Open the five review sheets and the CSV side by side. For any row you disagree with, change `action`
   (`drop`, `relabel` + `new_class`, `adjust` + `new_box`, or empty to keep the box). For the "unsure" rows,
   fill in your decision or leave them empty.
2. Build the reviewed dataset (decisions change **train/val only**, so the main test set stays comparable):

       python data_tools/rdd_audit.py clean --root DATA/augmented --out DATA/clean_reviewed \
           --decisions data_tools/audit_results/proposed_label_fixes.csv

   As proposed, this drops 11 train boxes and relabels 2, on top of the automatic duplicate merges.
   Every change is written to `DATA/clean_reviewed/changes.csv`.
3. For a supplementary "relabelled test" result, build a second copy with
   `--decision-splits train,val,test` (8 test boxes dropped as proposed) and evaluate on it as well.
4. In the Kaggle Phase-2 notebook, set `DECISIONS` to your edited CSV. The `PC` phase then trains the final model
   **and** the baseline on the same reviewed labels, so the comparison stays fair.
