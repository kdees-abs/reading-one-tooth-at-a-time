# Clinical annotation protocol

The protocol used to build the private clinical dataset (201 periapical radiographs) whose results are reported in
the README. The images and annotations are not shared: they belong to patients. This document is shared so the
work can be judged and repeated.

## 1. Privacy first

- Each radiograph is exported from pixels only (no DICOM tags, no EXIF) and converted to grayscale PNG.
- Burned-in text (names, dates, clinic labels) is blacked out before annotation.
- Each case gets a patient **code**, never a name. The annotator confirms on every image that no identity is visible;
  an image without this confirmation cannot be approved.
- Images and annotations are never stored in a code repository.

## 2. Fixed splits, decided at upload

- Every patient is assigned to **Training**, **Validation** or **Test** when the image is uploaded, before any
  annotation, and the split never changes. All images of one patient are in the same split.
- Test images are annotated from scratch and are **never** shown with a model's suggestion.

## 3. What is annotated

| Structure | Rule |
|---|---|
| Tooth outline | One outline per visible tooth, following the outer edge of enamel, dentine, cementum and any restoration on that tooth. Partly visible teeth at the border are included. Implants and bridge pontics are not teeth. |
| CEJ | The point where enamel ends, on the mesial and the distal surface of each tooth. Not placed when hidden by a restoration, an overlap or the image border. |
| Apex | The radiographic end of each root as seen. Not placed when the root tip is outside the image. |
| Alveolar bone line | The crest of the alveolar bone between teeth, drawn as a line. |

General rule: **never place a landmark you cannot see.** A missing point is better than a guessed one.

## 4. Review and approval

- For training images only, the current best model may draft the annotation (shown dashed). The annotator corrects
  it; the final annotation is solid and is the annotator's own. The share of each draft that is kept is recorded, as
  a clinical measure of model progress.
- An image is **approved** only with the reviewer's initials, after automatic checks (for example, landmarks that do
  not belong to any tooth outline).
- An image is **rejected** when it cannot be annotated reliably: for example, identity still visible, a
  non-periapical image, or image quality too poor to see the structures. Rejected images are never used.

## 5. Use in experiments

- Only approved annotations are exported for training. The Test split is scored once per model and never used for
  any choice (thresholds and checkpoints are chosen on Validation).
- Every model is fine-tuned from a frozen starting checkpoint identified by its SHA-256 fingerprint, and a new model is
  kept only if it beats the previous one on the same Test set.
