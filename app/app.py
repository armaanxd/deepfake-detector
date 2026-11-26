from pathlib import Path

import gradio as gr
import joblib

from detector.clip_probe import extract_features, load_clip, pick_device, score
from detector.preprocess import standardize

_cache = {}


def _probe_path():
    here = Path(__file__).parent / "probe_B.joblib"
    return here if here.exists() else Path(__file__).parents[1] / "models" / "probe_B.joblib"


def _load():
    if not _cache:
        model, tf = load_clip("ViT-L-14", "openai", pick_device())
        _cache["v"] = (model, tf, joblib.load(_probe_path()))
    return _cache["v"]


def predict(img):
    if img is None:
        return {}
    model, tf, probe = _load()
    X = extract_features([standardize(img)], model, tf)
    p = float(score(probe, X)[0])
    return {"AI-generated": p, "Real": 1 - p}


INFO = """### How it works / where it fails
A frozen CLIP ViT-L/14 embeds the image (resized and center-cropped to 224px) and a logistic-regression probe turns the embedding into a probability.

- The probability is **calibrated on Stable Diffusion v1.4 only**.
- It works best on Stable-Diffusion-like images.
- It is weak on older generators (ADM, VQDM, BigGAN): close to chance.
- The output is a probability, **not proof**.

Details and evaluation: [GitHub repo](https://github.com/armaanxd/deepfake-detector)
"""

demo = gr.Interface(
    predict,
    gr.Image(type="pil", label="Image"),
    gr.Label(num_top_classes=2, label="Verdict"),
    title="Deepfake image detector",
    article=INFO,
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
