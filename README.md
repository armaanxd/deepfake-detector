# Deepfake image detector: does it work on generators it has never seen?

I trained two detectors on images from one AI image generator, then tested them on eight. Both do well on the generator they know. Model B holds up much better on the others, though it is still weak on ADM, VQDM and BigGAN.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/armaanxd/deepfake-detector/blob/main/notebooks/demo_colab.ipynb)

## 1. Problem

A detector that scores 99% on the generator it was trained on is not very useful. New generators appear every few months. The real question is whether it still works on one it has never seen.

I compare two approaches:

- **Model A:** ConvNeXt-Tiny (an image CNN) fine-tuned end to end on Apple MPS. Best epoch was 3, and it early-stopped after epoch 5.
- **Model B:** a frozen CLIP ViT-L/14 (a large pretrained vision model) with a logistic regression on top. This is called a linear probe: CLIP is not changed, and only a small classifier learns from its features. The regularisation setting is C=10.

## 2. Dataset and licence

The data is [GenImage](https://github.com/GenImage-Dataset/GenImage), loaded through the Hugging Face mirror `nebula/GenImage-arrow`. It has real ImageNet photos and fakes from eight generators: Stable Diffusion v1.4 (sd14), SD v1.5 (sd15), Midjourney, ADM, GLIDE, Wukong, VQDM and BigGAN.

GenImage is released under **CC BY-NC-SA** (non-commercial, share-alike). Images are not in this repo. The scripts below download them.

## 3. Protocol

- Train on **sd14 only**: 5,000 real and 5,000 fake images, plus a validation split.
- Test on about 1,000 held-out images (half real, half fake) for each of the 8 generators. The train and test files do not overlap (checked by hash).
- sd15 (a direct successor of sd14) and Wukong (also SD-based) count as "in-distribution". Midjourney, ADM, GLIDE, VQDM and BigGAN are the unseen tests.

Metrics:

- **AUC:** the chance that a random fake scores higher than a random real image. 0.5 is a coin flip, 1.0 is perfect. Below 0.5 means the scores are inverted. It does not depend on a threshold.
- **AP (average precision):** a similar ranking score that focuses on the fakes.
- **Accuracy at 0.5:** the share correct if you call anything with P(fake) of 0.5 or more "fake".

## 4. The shortcut trap, and two checks

In the raw dataset, the real images are JPEG files and the fakes are mostly PNG files. A model can score well by reading the file format and never look at the picture. That is a shortcut, not detection.

**Check 1: file metadata alone.** I trained a small classifier on file-level facts only (JPEG or not, size, byte count, JPEG quantisation table). It never sees pixels. It trains on the sd14 train split and tests on the sd14 test split.

| Stage | AUC from metadata only |
|---|---|
| raw files | **1.000** |
| after my preprocessing, format-matched | 0.520 |
| after my preprocessing, not matched | 0.528 |

On raw files, metadata alone is perfect. That confirms the trap. After preprocessing, it is close to chance.

Preprocessing resizes every image to 224x224 and saves it as JPEG quality 95. In the "match" version, fake images are also JPEG-compressed first at a random quality of 75 to 95, so they carry the same kind of artefacts as the real photos.

**Check 2: match vs no-match.** I ran model B on both versions. If B were only detecting compression, the two versions would differ a lot. For every generator except BigGAN, the AUCs are within about 0.01 of each other (for example sd14 0.986 vs 0.985, glide 0.877 vs 0.871). BigGAN differs, and is covered in the limitations. "B" in the rest of this README means the format-matched run.

## 5. Results

![AUC by generator](results/charts/auc_A_vs_B.png)

| generator | A AUC | B AUC | A AP | B AP | A acc | B acc |
|---|---|---|---|---|---|---|
| sd14 | 0.995 | 0.986 | 0.995 | 0.982 | 0.956 | 0.939 |
| sd15 | 0.993 | 0.984 | 0.992 | 0.983 | 0.937 | 0.934 |
| midjourney | 0.702 | 0.907 | 0.735 | 0.917 | 0.581 | 0.809 |
| adm | 0.467 | 0.699 | 0.487 | 0.687 | 0.498 | 0.572 |
| glide | 0.581 | 0.877 | 0.611 | 0.867 | 0.526 | 0.753 |
| wukong | 0.976 | 0.959 | 0.978 | 0.958 | 0.893 | 0.896 |
| vqdm | 0.569 | 0.716 | 0.570 | 0.695 | 0.518 | 0.571 |
| biggan | 0.376 | 0.675 | 0.413 | 0.601 | 0.489 | 0.515 |

- **A wins in-distribution** (sd14, sd15, wukong), by less than 0.02 AUC.
- **A collapses on the rest.** It is below chance on ADM (0.467) and BigGAN (0.376). That means its scores are inverted: on those generators it tends to rate fakes as more real than the real photos.
- **B is much better on every unseen non-SD generator:** Midjourney 0.907 vs 0.702, GLIDE 0.877 vs 0.581, ADM 0.699 vs 0.467, VQDM 0.716 vs 0.569, BigGAN 0.675 (0.524 without format-matching) vs 0.376. Still, ADM, VQDM and BigGAN stay weak for B.

Accuracy at 0.5 tells a similar story:

![Accuracy by generator](results/charts/acc_A_vs_B.png)

Example outputs from the test set, with B's P(fake) score:

![Four example test images with B's scores](results/charts/demo_preview.png)

Model A's weights are not shipped in this repo. Only B's probe (`models/probe_B.joblib`) is.

## 6. B ranks well but its threshold does not transfer

For B, AUC is well above accuracy at 0.5 on the generators (sd14 is shown for reference):

| generator | B AUC | B acc at 0.5 | gap |
|---|---|---|---|
| sd14 | 0.986 | 0.939 | 0.047 |
| midjourney | 0.907 | 0.809 | 0.099 |
| glide | 0.877 | 0.753 | 0.124 |
| adm | 0.699 | 0.572 | 0.127 |
| vqdm | 0.716 | 0.571 | 0.145 |
| biggan | 0.675 | 0.515 | 0.160 |

The gap grows with distance from sd14. B still orders images reasonably, but the cut-off of 0.5 was learned on sd14 and is too high for other generators. At 0.5, B flags about 6 to 9% of real images as fake on every generator, but catches only 23% of ADM fakes, 22% of VQDM fakes and 9% of BigGAN fakes (versus 94% of sd14 fakes). A threshold picked per generator would score better, but you cannot know the generator in advance.

## 7. Failure patterns

Each grid shows the 20 most confident mistakes. Titles read generator, true label, score.

Model A:

![Model A top errors](results/charts/errors_A.png)

Model B:

![Model B top errors](results/charts/errors_B.png)

Three patterns, each checked against `scores_A.csv` and `scores_B_match.csv` (label 1 = fake, 500 fakes and about 500 real photos per generator):

1. **Every confident mistake is a missed fake, never a false alarm.** All 20 images in each grid are fakes scored close to 0, so both models called them real. False alarms stay low and flat across generators: A flags 1 to 4% of real photos as fake, B flags 6 to 9%. The failure is one-sided: anything that doesn't look like SD v1.4 falls back to "real".
2. **A is confidently wrong, B is mostly unsure.** A misses all 500 BigGAN fakes and gives 462 of them a score below 0.01. On ADM it misses 493 of 500, with 411 below 0.01. B misses many of the same fakes (455 BigGAN, 385 ADM), but only 67 and 86 of those score below 0.01. B's misses sit closer to the threshold, which fits section 6: its ranking survives better than its 0.5 cut-off.
3. **The two models fail on different images.** A's top 20 is 15 BigGAN, 2 ADM, 2 GLIDE and 1 VQDM. In the grid they are small, soft, smeared objects (animals, crabs, birds) on plain backgrounds, the 128px BigGAN look. B's top 20 is 12 ADM, 5 VQDM and one each from GLIDE, Midjourney and BigGAN. They are busy everyday snapshots (foliage, crowds, carousels, people) that look like ordinary ImageNet photos. My reading is that A learned SD v1.4's texture fingerprint, so soft low-resolution fakes look nothing like "fake" to it, while B's CLIP features judge content and style, so fakes with realistic snapshot content fool it. That is an interpretation from the grids, not something I tested.

## 8. Limitations

- **BigGAN is sensitive to preprocessing, and near chance either way.** B's BigGAN AUC is 0.675 with format-matching and 0.524 without. Matching scores higher, but neither is good. I have two untested explanations. First, BigGAN images are 128px and get upscaled to 224, so resize artefacts may dominate. Second, format-matching may add a fake-only artefact (the fakes are JPEG-compressed at 128px and then upscaled), so 0.675 may partly be a preprocessing cue that the metadata check cannot see. I have not tested either. For the other generators, match and no-match are within about 0.01 AUC, which is the evidence that B is not relying on compression detection.
- **Everything is calibrated to SD v1.4.** Both models were trained on one generator, so the 0.5 threshold is tuned to it (see section 6).
- **Images only.** No video, no audio, and no images that have been edited, re-compressed by a social site, or screenshotted. I have not tested robustness to those.
- **One training run each.** No confidence intervals. Small differences, such as A vs B on sd15, are not meaningful.
- **Seeds.** The published A numbers come from one run made before training was seeded. Seeding was added afterward, so a rerun reproduces within noise, not bit for bit.
- **Model A weights are not shipped.** Only B's probe is.

## 9. Demo

Try model B on your own images in Colab: [notebooks/demo_colab.ipynb](https://colab.research.google.com/github/armaanxd/deepfake-detector/blob/main/notebooks/demo_colab.ipynb). A small Gradio app is in `app/`.

## 10. How to reproduce

```bash
pip install -e ".[dev]"
python scripts/download_subset.py
python scripts/prepare_data.py
python scripts/run_shortcut_check.py
python scripts/run_clip.py --proc data/proc_match --tag match
python scripts/run_clip.py --proc data/proc_nomatch --tag nomatch
python scripts/run_cnn.py --proc data/proc_match
python scripts/make_report.py
python -m pytest -q -m "not slow"
```

The raw data download is large. Model A was trained on Apple MPS.
