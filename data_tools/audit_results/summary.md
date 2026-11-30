# Dataset audit summary

Root: `<RDD_2022India_balanced_augmented>`

## Images

| split | images | positive | background | objects |
|---|---:|---:|---:|---:|
| train | 5456 | 2290 | 3166 | 3750 |
| val | 1172 | 465 | 707 | 743 |
| test | 1166 | 441 | 725 | 723 |

Image sizes: {'720x720': 7794}

## Objects per class

| split | D00 | D10 | D20 | D40 |
|---|---:|---:|---:|---:|
| train | 1171 | 150 | 1452 | 977 |
| val | 223 | 11 | 307 | 202 |
| test | 229 | 7 | 286 | 201 |

## COCO size bins at 640 px

| split | large | medium | small |
|---|---:|---:|---:|
| train | 2171 | 1519 | 60 |
| val | 468 | 264 | 11 |
| test | 409 | 304 | 10 |

## Relative-area bins (small <1%, medium 1-5%, large >=5% of image)

| split | large | medium | small |
|---|---:|---:|---:|
| train | 1353 | 1635 | 762 |
| val | 299 | 310 | 134 |
| test | 271 | 318 | 134 |

## Elongation bins (long side / short side)

| split | compact(<2) | elongated(2-4) | thin(>=4) |
|---|---:|---:|---:|
| train | 2322 | 1113 | 315 |
| val | 490 | 207 | 46 |
| test | 454 | 228 | 41 |

Relative-area bins on the test split, per class: {"D00": {"medium": 135, "small": 68, "large": 26}, "D10": {"medium": 4, "large": 2, "small": 1}, "D20": {"large": 216, "medium": 66, "small": 4}, "D40": {"medium": 113, "small": 61, "large": 27}}

Elongation by class (all splits): {"D00": {"compact(<2)": 1088, "elongated(2-4)": 442, "thin(>=4)": 93}, "D10": {"thin(>=4)": 122, "elongated(2-4)": 27, "compact(<2)": 19}, "D20": {"compact(<2)": 1131, "elongated(2-4)": 823, "thin(>=4)": 91}, "D40": {"compact(<2)": 1028, "elongated(2-4)": 256, "thin(>=4)": 96}}

Share of boxes wider than tall, by class: {"D00": 0.274, "D10": 0.929, "D20": 0.883, "D40": 0.464}

Median box width x height in px (native), by class: {"D00": [80.0, 120.0], "D10": [238.1, 47.4], "D20": [290.0, 164.0], "D40": [88.0, 87.0]}

## Flags

| issue | train | val | test | images |
|---|---:|---:|---:|---:|
| CROSS_CLASS | 3 | 0 | 2 | 5 |
| DOUBLED_ANNOTATION | 6 | 2 | 2 | 5 |
| DUP_SAME_CLASS | 4 | 2 | 2 | 5 |
| GROUP_BOX | 76 | 18 | 19 | 110 |
| LOOSE_BOX | 117 | 22 | 20 | 151 |
| NEAR_DUP_IMAGE | 0 | 0 | 0 | 1 |
| ORIENT_MISMATCH | 6 | 2 | 1 | 9 |
| OUT_OF_BOUNDS_SUBPIXEL | 85 | 10 | 12 | 103 |
| PAINT_IN_POTHOLE | 6 | 0 | 4 | 10 |

Test images with a near-duplicate frame in another split: 1 of 1166
