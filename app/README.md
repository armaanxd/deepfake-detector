---
title: Deepfake Image Detector
emoji: 🕵️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
license: cc-by-nc-sa-4.0
---

# Deepfake image detector

Frozen CLIP ViT-L/14 + logistic regression, trained on Stable Diffusion v1.4 images. Code: https://github.com/armaanxd/deepfake-detector

Dataset note: training data derives from a CC BY-NC-SA dataset, so this Space is released under CC BY-NC-SA 4.0 (non-commercial, share-alike).

Deploy: copy `src/detector/` and `models/probe_B.joblib` next to `app.py` in the Space.
