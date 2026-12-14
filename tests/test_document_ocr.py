"""Regression checks for document layout without model weights or private images."""
from io import BytesIO

import pytest
from PIL import Image, ImageDraw

from document_ocr import segment


def page():
    image = Image.new("L", (480, 300), 255)
    draw = ImageDraw.Draw(image)
    for y in [40, 100, 214]:
        for x in [28, 178, 328]:
            for a in [x, x+38]:
                draw.rectangle((a, y, a+34, y+4), fill=0)
                draw.rectangle((a+5, y, a+24, y+27), fill=0)
                draw.line((a+5, y+27, a+40, y+40), fill=0, width=2)
            draw.ellipse((x+10, y-14, x+19, y-5), fill=0)
    return image


@pytest.mark.parametrize("tilt", [0, 3, -2])
def test_page_order_and_diacritics(tilt):
    _, angle, regions = segment(page().rotate(tilt, expand=True, fillcolor=255))
    assert abs(angle+tilt) < .5
    assert [r.line for r in regions] == [1]*3 + [2]*3 + [3]*3
    assert [r.paragraph for r in regions] == [1]*6 + [2]*3
    assert all(r.headline >= 14 and r.box[3] >= 52 for r in regions)
    assert not any(r.punctuation for r in regions)


def test_blank():
    with pytest.raises(ValueError):
        segment(Image.new("L", (400, 400), 255))


def test_pdf_selection():
    pytest.importorskip("pypdfium2")
    pytest.importorskip("fastapi")
    from web_demo.api import document_page, HTTPException

    buf = BytesIO()
    page().convert("RGB").save(buf, "PDF", save_all=True, append_images=[Image.new("RGB",(200,300),"white")])
    img, count = document_page(buf.getvalue(), 2)
    assert count == 2 and img.width < img.height
    with pytest.raises(HTTPException) as err:
        document_page(buf.getvalue(), 3)
    assert err.value.status_code == 400


def test_touching_mark_separated_from_tail():
    import cv2
    import numpy as np
    from document_ocr import _detach_accents

    mask = np.zeros((140, 100), dtype=np.uint8)
    mask[20:51, 10:35] = 1
    cv2.line(mask, (25, 50), (45, 60), 1, 1)
    mask[60:68, 45:47] = 1
    mask[68:75, 40:54] = 1
    _, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    assert ids[30, 20] == ids[70, 45]
    ids, _ = _detach_accents(mask, ids, stats, [20, 76], 40)
    assert ids[30, 20] != ids[70, 45] != 0


def test_punctuation():
    import numpy as np
    from document_ocr import _edge_marks

    ink = np.zeros((40, 6), dtype=np.uint8)
    ink[:30, 1:5] = 1
    ink[34:, :] = 1
    assert _edge_marks(ink, 3, 42)[2] == "!"
    ink[30:34, 1:5] = 1
    assert _edge_marks(ink, 3, 42)[2] != "!"
    colon = np.zeros((18, 6), dtype=np.uint8)
    colon[:6] = colon[12:] = 1
    assert _edge_marks(colon, -7, 42)[2] == ":"


def test_scoring_never_corrects_reference_words():
    from document_ocr.evaluate import score

    assert score("ab- c\u200c", "ab c", True)["wer"] == 0
    assert score("ab- c\u200c", "ab c")["wer"] == 1
    assert score("a bc", "a b c", True)["word_edits"] == 2
    assert score("a b", "a b \u25a1", True)["differences"][0]["operation"] == "insert"
    assert score("a b", "a", True)["differences"][0]["operation"] == "delete"
