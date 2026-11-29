# Reading one tooth at a time

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24649744.svg)](https://doi.org/10.5281/zenodo.24649744)

**Clinician-inspired close-up views for landmark detection on periapical radiographs**

A dentist does not read a periapical radiograph all at once. They look at one tooth, mentally turn it upright, and
follow it from the crown to the root tip. This repository tests whether a neural network benefits from being shown
radiographs the same way, with no extra labels.

![Three ways to show the same radiograph to the network](figures/method.png)

The task is to locate two landmarks that dentists use every day: the **cemento-enamel junction (CEJ)**, the reference
point for measuring bone loss, and the **root apex**, the reference for root length and periapical disease. The
network, its training budget and its data stay the same. Only the view changes:

| View | What the network sees | Samples per radiograph |
|---|---|---|
| Whole radiograph | the full image, as most pipelines do | 1 |
| Tooth crop | one tooth and its surroundings, axis-aligned | one per tooth |
| **Upright tooth** | one tooth, turned so its long axis is vertical | one per tooth |

## My role

I am a dentist. This repository shows how I took a question from my clinical work to a fair, reproducible test.

- **The question is mine.** It comes from how I read periapical radiographs in the clinic: one tooth at a time,
  turned upright in my mind, from the crown to the root tip. I wanted to know whether a model benefits from the same
  habit.
- **The clinical data are mine.** I collected 201 clinical radiographs with patient consent and annotated every tooth
  outline, CEJ and apex myself ([protocol](docs/annotation-protocol.md)). I kept 40 of them aside as a Test set,
  annotated from scratch and never used for training or for any choice.
- **The public test was my decision:** check the idea on an open dataset that anyone can reproduce, give every view
  the same network and budget, and publish the result whether or not it supported the idea. On the public data it
  did not, and that is reported below as it is.
- **The code was written, and the experiments run, by an AI coding assistant under my direction.** I reviewed the
  design, every result and this text, and I am responsible for all of it.

## Results

### Public benchmark (DenPAR, fully reproducible)

With the reference tooth outlines given to every view, **the close-up views did not help on DenPAR**. The whole
radiograph was as good or slightly better (200 test radiographs, 1,201 CEJ and 913 apex reference points):

| Landmark, DenPAR Test (200 radiographs) | Whole radiograph | Tooth crop | Upright tooth |
|---|---|---|---|
| CEJ F1 (95% CI) | **0.76** (0.73–0.79) | 0.74 (0.71–0.77) | 0.74 (0.71–0.76) |
| Apex F1 (95% CI) | **0.91** (0.90–0.93) | 0.90 (0.88–0.92) | 0.90 (0.88–0.92) |
| Apex recall | **91%** | 87% | 87% |
| Median error, CEJ / apex (px) | **5.4 / 6.0** | 5.9 / 6.1 | 5.8 / 6.4 |

![F1 of the three views on the DenPAR test split](figures/results.png)

- Upright minus whole: CEJ F1 **−0.02** (95% CI −0.04 to −0.002), apex F1 −0.01 (−0.03 to +0.001). Paired over the
  same radiographs.
- Turning the tooth upright added nothing over a plain crop (CEJ −0.001, apex −0.003; both CIs include zero).
- The close-up views kept apex precision slightly higher (0.94 vs 0.92) but found fewer apices.

**What this means.** The clinical gain below did not carry over to this setting. Two differences between the
settings may explain it; neither has been tested yet:

1. Here every view is given the reference tooth outlines through the focus channel, so the whole-radiograph model
   is already told where each tooth is. On the clinical data the teeth were predicted by a model.
2. The clinical whole-radiograph model found only 23% of apices, so there was much more room to gain. On DenPAR the
   whole radiograph already finds 91%.

The next experiment is therefore the same comparison on DenPAR with the teeth found by a model, as in the clinic.

The examples below were chosen by a fixed rule, not by eye: the test radiograph where the upright view found the
most extra apices, a typical one (median difference), and the one where the whole radiograph did best.

![Whole radiograph vs upright tooth on three test radiographs](figures/examples.png)

### Clinical radiographs (private data, numbers only)

The same idea was first developed on real clinical radiographs in [KDESMILE](#context), a dental AI platform I am
building. I collected and annotated these radiographs myself (201 radiographs, 627 tooth outlines, 579 CEJ points,
529 apices; protocol in [`docs/annotation-protocol.md`](docs/annotation-protocol.md)). They are patient images, so they
are **not shared**; only the results are. The Test split is 40 radiographs that were never used for training or for any
choice, and that were annotated from scratch. In this setting the teeth are found by the model itself, not given.

| Landmark, clinical Test (40 radiographs) | Whole radiograph | Tooth crop | Upright tooth |
|---|---|---|---|
| CEJ F1 | 0.37 | 0.39 | **0.47** |
| Apex F1 | 0.35 | 0.58 | **0.61** |
| Apex recall | 23% | 55% | **56%** |
| Median apex error (px) | – | 12.6 | **10.1** |

- On the same predicted teeth, reading each tooth in its own window raised apex F1 by **+0.19 (95% CI +0.07 to
  +0.33)**, more than doubling recall at similar precision.
- Turning the tooth upright helped further on both landmarks (CEJ +0.07, apex +0.02), but 40 radiographs are not
  enough to prove that second step (95% CIs include zero). On the public benchmark above (200 radiographs, reference
  teeth) the upright step added nothing.
- The whole-radiograph column is the clinically fine-tuned whole-image model. Fine-tuning that model on my
  annotations had already raised tooth-detection F1 from 0.79 to 0.92 (ΔF1 +0.13, 95% CI +0.06 to +0.20).
- A negative result worth sharing: automatic contrast enhancement, which makes radiographs look better to people,
  made the model worse (apex F1 0.35 → 0.23). The model now always receives the original pixels.

## Method

**One sampling routine for every view.** A view is a square window placed over the radiograph: the whole image, or
one tooth's box grown by 25% on each side. For the upright view the window is first rotated by the angle that makes
the tooth's first principal axis vertical. Because a long axis has no direction, the tooth is shown crown-up or
crown-down at random during training ([`closeup/data.py`](closeup/data.py)).

**One network.** ResNet-18 encoder (ImageNet weights) with a light feature-pyramid decoder, predicting a heatmap for
each landmark and trained with a penalty-reduced focal loss ([`closeup/model.py`](closeup/model.py)). The input has
three channels: the image twice, and a *focus* channel marking the teeth (whole view) or the tooth being read (crop and
upright views). In training the tooth mask is randomly grown or shrunk, because a predicted mask is never exact.

**Same budget.** Every view gets the same number of training windows (12,000), the same optimiser, schedule and
intensity augmentation. The checkpoint with the lowest validation loss is kept ([`closeup/train.py`](closeup/train.py)).

**Fair scoring** ([`closeup/evaluate.py`](closeup/evaluate.py)):

- **Oracle teeth.** All views use the reference tooth outlines, so the comparison isolates *how a tooth is read*, not
  how well teeth are found. (The clinical results above use predicted teeth.)
- **Tolerance from the annotators.** DenPAR contains 13 radiographs twice, each annotated separately. Their landmarks
  disagree by a median of 6.9 px (CEJ) and 12.6 px (apex). A prediction counts as correct within **twice** that:
  13.8 px and 25.1 px ([`scripts/annotation_spread.py`](scripts/annotation_spread.py)).
- **Validation for every choice.** Each method's decision threshold is chosen on the validation split. The test split
  is scored once.
- **Uncertainty.** 95% confidence intervals by bootstrap over test radiographs; differences between methods are paired
  (same radiographs).

**A clean split.** The published DenPAR release contains duplicates across splits, including two copies of test
images in the training and validation sets. They were found and removed before any experiment; the test split is
unchanged ([`docs/split-audit.md`](docs/split-audit.md)).

## Reproduce

```bash
pip install -r requirements.txt
python scripts/download_denpar.py --out data/DenPAR          # 141 MB, MD5-checked
python -m pytest -q tests                                     # geometry and scoring unit tests

D=data/DenPAR/Dataset
for m in whole crop upright; do
  python -m closeup.train --method $m --data $D --out runs/$m
  for s in val test; do
    python -m closeup.evaluate predict --method $m --ckpt runs/$m/best.pt --split $s --data $D --out preds
  done
done
python -m closeup.evaluate report --preds preds --out results
python scripts/make_figures.py --data $D --results results/results.json --preds preds --out figures
```

Everything runs on a CPU: about 6 hours of training in total (whole 3.2 h, crop 1.4 h, upright 1.3 h) on a 4-core machine, no GPU needed.

## Repository layout

```
closeup/
  data.py        DenPAR reading, leakage-free split, the three views, network input and targets
  model.py       ResNet-18 heatmap network and focal loss
  train.py       training, identical for every view
  evaluate.py    prediction, matching, thresholds from validation, bootstrap confidence intervals
scripts/
  download_denpar.py    download + MD5 check
  find_duplicates.py    exact / near-duplicate search across splits
  annotation_spread.py  how much two annotations of the same radiograph disagree
  make_figures.py       the figures in this README
docs/
  split-audit.md        what was wrong with the published splits and what was done
  annotation-protocol.md  the protocol used for the private clinical dataset
results/results.json    the numbers in this README
tests/                  unit tests (no data needed)
```

## Limitations

- DenPAR comes from one source; the clinical set from one clinic. Neither is a multi-centre evaluation.
- The DenPAR experiment gives every method the reference tooth outlines. In real use the teeth must be found first,
  and errors there propagate (the clinical results include that effect).
- Distances are in pixels; DenPAR does not provide the sensor pixel size, so millimetres cannot be reported.
- The PCA long axis is a rough axis for multi-rooted molars.
- Each view gets the same 12,000 training windows. The whole view saw its 633 training windows 19 times and its
  validation loss levelled off; the crop and upright views saw 2,811 windows 4 times, and their best validation
  loss came at the last pass. A longer budget might change the comparison; this has not been tested.
- One training run (seed 0) per view. Differences of 0.01–0.02 F1 could change with another seed.
- These are research results, not a validated clinical device.

## Context

This work is part of **KDESMILE**, a clinical decision-support platform for dentistry that I am developing: an
annotation workspace, radiograph models, a safety-constrained clinical reasoning layer and CBCT planning. The platform
itself and its clinical data are not part of this repository.

## How to cite

> Abbas, K. N. (2026). *Reading one tooth at a time: clinician-inspired close-up views for dental landmark detection*
> (v1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.24649744

## Data and licence

- **DenPAR:** Rasnayaka S., Bandara D. L., Jayasundara A., Jayasinghe R., Wimalasiri C., Rathnayake P.,
  Wijerathne S., Ragel R. *DenPAR: Annotated Intra-Oral Periapical Radiographs Dataset.* Zenodo,
  doi:[10.5281/zenodo.16645076](https://doi.org/10.5281/zenodo.16645076). Licensed CC BY 4.0. The images in
  `figures/` are derived from DenPAR test radiographs under that licence.
- **Code:** MIT ([`LICENSE`](LICENSE)).

## Author

**Kdes Naji Abbas**, BDS. Dentist and teaching assistant in restorative dentistry and oral radiology, Iraq.
[LinkedIn](https://www.linkedin.com/in/kidees-naji-42ab743a3)
