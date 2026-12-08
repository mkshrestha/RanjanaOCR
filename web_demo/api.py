"""Serve the OCR demo and run inference through the existing model helpers."""

from copy import deepcopy
from functools import lru_cache
from io import BytesIO
import logging
import os
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from scripts.transliteration import CANDRA_VOWEL_MAP
from utils.text import normalize_text

ROOT = Path(__file__).resolve().parents[1]
DIST = Path(__file__).resolve().parent / "frontend" / "dist"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 12_000_000
MODELS = {
    "crnn": ("RANJANA_CRNN_CHECKPOINT", "outputs/crnn/stage1_characters/best.pt"),
    "trocr": ("RANJANA_TROCR_CHECKPOINT", "outputs/trocr/stage1_characters/best"),
}
inference_lock = Lock()
logger = logging.getLogger(__name__)
app = FastAPI(title="Ranjana OCR")


def checkpoint_path(name):
    variable, default = MODELS[name]
    path = ROOT / Path(os.environ.get(variable, default)).expanduser()
    return path.resolve()


def has_checkpoint(name, path):
    if name == "crnn":
        return path.is_file()
    return path.is_dir() and (path / "config.json").is_file()


@lru_cache(maxsize=2)
def load_model(name, path):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "crnn":
        from models.crnn.runtime import load_checkpoint

        model, state = load_checkpoint(path, device)
        return device, model.eval(), state

    from models.trocr.model import load_trocr

    processor, model = load_trocr(path, device)
    return device, model.eval(), processor


def recognize(name, image, path):
    import torch

    device, model, state = load_model(name, path)
    with torch.inference_mode():
        if name == "crnn":
            from models.crnn.data import _prepare_image
            from models.crnn.decoding import greedy_decode

            config = state["config"]
            tensor = _prepare_image(
                image, int(config["image_height"]), int(config["max_width"]), bool(config["clahe"]),
                float(config["clahe_clip_limit"]), tuple(config["clahe_grid_size"]),
            ).unsqueeze(0).to(device)
            lengths = model.output_lengths(torch.tensor([tensor.shape[-1]]))
            text = greedy_decode(model(tensor), state["vocabulary"], lengths)[0]
        else:
            from models.trocr.preprocessing import PreprocessConfig, preprocess_image

            processed = preprocess_image(image, PreprocessConfig(do_deskew=False, do_binarize=False, do_clahe=True))
            pixels = state(images=[processed], return_tensors="pt").pixel_values.to(device)
            length = getattr(model.generation_config, "max_length", None) or 24
            ids = model.generate(pixels, max_length=length, num_beams=4)
            text = state.tokenizer.batch_decode(ids, skip_special_tokens=True)[0]
    return normalize_text(text, "NFC", True)


def read_image(payload):
    try:
        with Image.open(BytesIO(payload)) as source:
            if source.format not in {"JPEG", "PNG", "WEBP"}:
                raise HTTPException(415, "Choose a PNG, JPEG, or WebP image.")
            if source.width * source.height > MAX_PIXELS:
                raise HTTPException(413, "Choose a crop smaller than 12 megapixels.")
            return ImageOps.exif_transpose(source).copy()
    except Image.DecompressionBombError as error:
        raise HTTPException(413, "Choose a smaller image.") from error
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(400, "This image could not be opened.") from error


@lru_cache(maxsize=1)
def devanagari_scheme():
    iast = deepcopy(sanscript.SCHEMES[sanscript.IAST])
    devanagari = sanscript.SCHEMES[sanscript.DEVANAGARI]
    for glyph, symbol in CANDRA_VOWEL_MAP.items():
        section = "vowels" if glyph in devanagari["vowels"] else "vowel_marks"
        iast[section][glyph] = symbol
    return sanscript.SchemeMap(iast, devanagari)


def to_devanagari(text):
    return normalize_text(transliterate(text, scheme_map=devanagari_scheme()), "NFC", True)


def predictions(image):
    result = {}
    with inference_lock:
        for name in MODELS:
            path = checkpoint_path(name)
            if not has_checkpoint(name, path):
                result[name] = {"status": "unavailable", "message": "Checkpoint not configured."}
                continue
            try:
                text = recognize(name, image.copy(), path)
                result[name] = {"status": "ok", "iast": text, "devanagari": to_devanagari(text)}
            except Exception:
                logger.exception("%s inference failed", name)
                result[name] = {"status": "error", "message": "Prediction failed. Check the local server log."}
    return result


@app.get("/api/models")
def available_models():
    return {name: has_checkpoint(name, checkpoint_path(name)) for name in MODELS}


@app.post("/api/recognize")
async def upload_crop(image: UploadFile):
    try:
        payload = await image.read(MAX_BYTES + 1)
    finally:
        await image.close()
    if len(payload) > MAX_BYTES:
        raise HTTPException(413, "Choose an image under 10 MB.")
    return await run_in_threadpool(lambda: predictions(read_image(payload)))


if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
else:
    @app.get("/")
    def frontend():
        raise HTTPException(503, "Build the React frontend from web_demo/frontend first.")

