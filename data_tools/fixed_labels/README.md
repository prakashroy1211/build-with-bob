# Labels v2 (official RDD India annotations, 4 classes)

`india_labels_v2_official.zip` holds one YOLO label file per image of
`aiswarya9302/RDD_2022India_balanced_augmented` (`{split}/labels/{stem}.txt`, 7,794 files). The labels come from the
official RDD India Pascal-VOC annotations with the standard mapping D00→0, D10→1, D20→2, D40→3; D01, D11, D43, D44
and D50 are dropped. The 88 augmented copies get the official boxes through their recovered affine warp. No review
decisions are applied in this zip. `rebuild_from_official.py apply --decisions ...` applies them
(`../audit_results/label_decisions_v2.csv`).

Built with `data_tools/rebuild_from_official.py build` from the RDD2020 India annotations (identical to the RDD2022
India release). Why this was needed and what was checked: `docs/LABEL_FIX_V2.md`.

The annotations are derived from the Road Damage Dataset by Arya et al. (RDD2020 / RDD2022). Cite their papers, and
keep the original dataset's licence and attribution when you share these files.

On Kaggle: Kaggle unpacks this zip into a folder `india_labels_v2_official/` when the repository is uploaded as a
dataset. `rebuild_from_official.py apply` (and the notebooks) read that folder directly; nothing has to be re-zipped.
