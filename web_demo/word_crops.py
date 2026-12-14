"""Match the scale, headline position and margins of isolated typed words to the CRNN renders."""
from collections import defaultdict
from math import exp

import cv2
import numpy as np
from PIL import Image
from utils.image import ensure_light_background, flatten_to_rgb


def _level(gray, mask, box):
    """Correct slight tilt only when a much stronger horizontal stroke appears."""
    x, y, w, h = box
    if w < 28 or w < h or mask.sum(axis=1).max() >= 0.55*w:
        return gray
    ys, xs = np.where(mask)
    stride = max(1, len(xs)//40000)
    xs, ys = xs[::stride], ys[::stride]

    def strength(angle):
        rows = np.rint(ys - xs*np.tan(np.deg2rad(angle))).astype(int)
        return np.bincount(rows-rows.min()).max()

    score, angle = max((strength(a), a) for a in range(-7, 8))
    if score < strength(0)*1.35 or score*stride < w*0.45:
        return gray
    pad = int(np.ceil(w*0.14))
    matrix = cv2.getRotationMatrix2D((x+w/2, y+h/2), angle, 1)
    matrix[:, 2] += pad
    return cv2.warpAffine(gray, matrix, (gray.shape[1]+2*pad, gray.shape[0]+2*pad),
                          flags=cv2.INTER_CUBIC, borderValue=255)


def word_views(image, height, max_width, *, headline=None):
    """Return candidate grayscale views. Keep the original when already in range."""
    gray = ensure_light_background(np.asarray(flatten_to_rgb(image).convert("L")))
    # Exclude compression noise from geometry but keep grayscale edges during inference.
    if max(gray.shape) > 2048:
        scale = 2048 / max(gray.shape)
        if headline is not None:
            headline = round(headline*scale)
        gray = cv2.resize(gray, tuple(max(1, round(i*scale)) for i in gray.shape[::-1]), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(gray, [0.2, 95])
    if hi-lo < 25:
        return []
    gray = np.clip((gray.astype(np.float32)-lo)*(255/(hi-lo)), 0, 255).astype(np.uint8)
    mask = (gray < 150).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    if h < 4 or w < 4:
        return []
    # At height 64, one font's diagonal tails can consume most of its right
    # margin. Check the total whitespace instead of enforcing symmetric borders.
    unit = 64 / gray.shape[0]
    margins = (x * unit, (gray.shape[1]-x-w) * unit)
    if (headline is None and min(margins) >= 2 and 15 <= sum(margins) <= 36 and 20 <= h*unit <= 53
            and 24 <= (y+h/2)*unit <= 42 and hi-lo > 150):
        return [image]
    if headline is None:
        gray = _level(gray, mask, (x, y, w, h))
    mask = (gray < 150).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(mask)
    if h < 4 or w < 4:
        return []
    profile = mask[y:y+h, x:x+w].sum(axis=1)
    top = int(profile.argmax())
    # A Ranjana headline is normally the densest horizontal row.
    body = h - top
    if headline is not None and y-2 <= headline < y+.55*h:
        # Refine within the headline stroke, never jump to a darker body row.
        if abs(y+top-headline) > max(2, round(.06*h)):
            top = max(0, headline-y)
        body = h-top
    elif body < h * 0.45 or profile[top] < w * 0.32:
        top, body = round(h * 0.2), round(h * 0.8)
    views = []
    ratio = height / 64
    for target in (24, 28, 22, 26, 30):
        # Cap scale to preserve upper vowel signs and avoid clipping very long words.
        scale = min(target*ratio/body, 21*ratio/max(top,1), (max_width-26*ratio)/w)
        if scale <= 0:
            continue
        width = min(max_width, round(w*scale + 26*ratio))
        matrix = np.array([[scale, 0, 13*ratio-x*scale],
                           [0, scale, 23*ratio-(y+top)*scale]])
        source = cv2.GaussianBlur(gray, (0, 0), min(6, 0.4/scale)) if scale < 0.65 else gray
        view = cv2.warpAffine(source, matrix, (width,height), flags=cv2.INTER_CUBIC, borderValue=255)
        views.append(Image.fromarray(view))
    return views


def read_word(image, model, state, device):
    """Pool greedy path weights across scales. Weights are not calibrated confidence."""
    from models.crnn.data import _prepare_image
    from models.crnn.decoding import greedy_decode

    cfg = state["config"]
    height, width = int(cfg["image_height"]), int(cfg["max_width"])
    scores = defaultdict(float)
    for view in word_views(image, height, width):
        tensor = _prepare_image(view, height, width, cfg["clahe"], cfg["clahe_clip_limit"],
                                tuple(cfg["clahe_grid_size"]))
        logits = model(tensor.unsqueeze(0).to(device))
        text = greedy_decode(logits, state["vocabulary"])[0]
        if text:
            score = logits.log_softmax(-1).amax(-1).sum().item()
            scores[text] += exp(score)
    return max(scores, key=scores.get, default="")
