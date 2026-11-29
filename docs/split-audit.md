# DenPAR split audit

Before any experiment, the published DenPAR release (Zenodo record 16645076, 1,000 radiographs: 650 training /
150 validation / 200 testing) was checked for problems that would make the test score unreliable.

## How

- Every image was hashed twice: SHA-256 (exact copies) and a 256-bit perceptual difference hash (near copies, such as
  re-saved or cropped images). `scripts/find_duplicates.py` lists every pair within 20 bits: it finds 15 pairs, all
  within 15 bits, and each one was checked.
- Annotations were overlaid on their images to find misaligned or inconsistent records.

## What was found and done

| Problem | Images | Action |
|---|---|---|
| Annotations rotated 180° relative to the image | 33, 88 | excluded |
| 4 tooth boxes but only 3 tooth masks | 803 | excluded |
| Image duplicated in the **test** split | 164 (training, = 166), 853 (validation, = 852) | non-test copy dropped, test kept intact |
| Training image duplicated in the **validation** split | 29 (= 158), 903 (= 899), 1029 (= 1028) | training copy dropped |
| Duplicate within the validation split | 1002 (= 113) | one copy kept |
| Duplicates within the training split | 4 (= 2), 315 (= 314), 880 (= 532), 1217 (= 1198), 564 (= 3), 563 (crop of 3) | one copy kept |
| Duplicate pairs whose two annotations disagree grossly | 1099/1100 (apex), 1256/1257 (tooth masks) | both copies dropped |

Final splits: **633 training / 148 validation / 200 test** radiographs. The published test split is unchanged, so
results remain comparable with other work on DenPAR, but no training image is a copy of a test image.

## A useful side effect: how much do annotators disagree?

The duplicate pairs were annotated separately, so they show how far two annotations of the same landmark fall apart.
`scripts/annotation_spread.py` matches the landmarks of the 13 pixel-identical pairs:

| Landmark | Matched pairs | Median spread | p75 | p90 |
|---|---|---|---|---|
| CEJ | 71 | 6.9 px | 13.1 px | 30.6 px |
| Apex | 59 | 12.6 px | 21.5 px | 35.1 px |

The evaluation tolerance is twice the median spread: **13.8 px for the CEJ and 25.1 px for the apex**. A model is
not asked to be more precise than the people who labelled the data.

The exclusion list lives in `closeup/data.py` (`EXCLUDE`) so every run uses the same splits.
