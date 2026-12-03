# Dataset audit summary

Root: `/tmp/claude-0/-home-user-build-with-bob/3f5ac9de-7f0b-567b-a790-87b5ad6ba7b4/scratchpad/data/rdd_v2`

## Images

| split | images | positive | background | objects |
|---|---:|---:|---:|---:|
| train | 5456 | 2276 | 3180 | 4970 |
| val | 1172 | 468 | 704 | 1021 |
| test | 1166 | 455 | 711 | 967 |

Image sizes: {'720x720': 7794}

## Objects per class

| split | D00 | D10 | D20 | D40 |
|---|---:|---:|---:|---:|
| train | 1170 | 150 | 1331 | 2319 |
| val | 223 | 11 | 281 | 506 |
| test | 229 | 7 | 286 | 445 |

## COCO size bins at 640 px

| split | large | medium | small | tiny |
|---|---:|---:|---:|---:|
| train | 2298 | 2317 | 353 | 2 |
| val | 499 | 448 | 74 | 0 |
| test | 457 | 427 | 83 | 0 |

## Relative-area bins (small <1%, medium 1-5%, large >=5% of image)

| split | large | medium | small |
|---|---:|---:|---:|
| train | 1419 | 1868 | 1683 |
| val | 297 | 391 | 333 |
| test | 298 | 354 | 315 |

## Elongation bins (long side / short side)

| split | compact(<2) | elongated(2-4) | thin(>=4) |
|---|---:|---:|---:|
| train | 3029 | 1642 | 299 |
| val | 644 | 335 | 42 |
| test | 584 | 346 | 37 |

Relative-area bins on the test split, per class: {"D00": {"medium": 135, "small": 68, "large": 26}, "D10": {"medium": 4, "large": 2, "small": 1}, "D20": {"large": 216, "medium": 66, "small": 4}, "D40": {"small": 242, "medium": 149, "large": 54}}

Elongation by class (all splits): {"D00": {"compact(<2)": 1088, "elongated(2-4)": 442, "thin(>=4)": 92}, "D10": {"thin(>=4)": 122, "elongated(2-4)": 27, "compact(<2)": 19}, "D20": {"compact(<2)": 1082, "elongated(2-4)": 740, "thin(>=4)": 76}, "D40": {"compact(<2)": 2068, "elongated(2-4)": 1114, "thin(>=4)": 88}}

Share of boxes wider than tall, by class: {"D00": 0.274, "D10": 0.929, "D20": 0.878, "D40": 0.909}

Median box width x height in px (native), by class: {"D00": [80.0, 120.0], "D10": [238.1, 47.4], "D20": [281.0, 162.0], "D40": [88.0, 50.0]}

## Flags

| issue | train | val | test | images |
|---|---:|---:|---:|---:|
| CROSS_CLASS | 13 | 3 | 5 | 17 |
| DOUBLED_ANNOTATION | 0 | 1 | 0 | 1 |
| GROUP_BOX | 50 | 12 | 18 | 80 |
| LOOSE_BOX | 154 | 31 | 26 | 195 |
| NEAR_DUP_IMAGE | 0 | 0 | 0 | 1 |
| ORIENT_MISMATCH | 5 | 2 | 1 | 8 |
| OUT_OF_BOUNDS_SUBPIXEL | 101 | 15 | 15 | 127 |
| PAINT_IN_POTHOLE | 254 | 57 | 46 | 258 |

Test images with a near-duplicate frame in another split: 1 of 1166
