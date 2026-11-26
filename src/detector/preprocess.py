import io
import random

from PIL import Image


def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def format_match(img: Image.Image, rng: random.Random) -> Image.Image:
    """JPEG-compress at original size with random quality so fakes carry JPEG artifacts like reals."""
    return _jpeg(img, rng.randint(75, 95))


def standardize(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    s = 256 / min(w, h)
    img = img.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BICUBIC)
    w, h = img.size
    l, t = (w - 224) // 2, (h - 224) // 2
    return _jpeg(img.crop((l, t, l + 224, t + 224)), 95)


def preprocess(img: Image.Image, is_fake: bool, match_format: bool, rng: random.Random) -> Image.Image:
    if match_format and is_fake:
        img = format_match(img, rng)
    return standardize(img)
