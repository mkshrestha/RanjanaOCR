"""Word crop geometry checks, independent of checkpoint availability."""
import numpy as np
from PIL import Image

from web_demo.word_crops import word_views


def test_empty_image_has_no_views():
    assert not word_views(Image.new("L", (64, 64), 255), 64, 1536)


def test_preserve_well_framed_image():
    a = np.full((64, 110), 255, dtype=np.uint8)
    a[23:49, 12:98] = 0
    image = Image.fromarray(a)
    assert word_views(image, 64, 1536)[0] is image


def test_tight_word_keeps_upper_marks_and_adds_margins():
    a = np.full((64, 64), 255, dtype=np.uint8)
    a[20:23, 1:63] = 0
    a[20:44, 12:19] = 0
    a[10:15, 42:46] = 0
    views = word_views(Image.fromarray(a), 64, 1536)
    assert len(views) == 5
    for view in views:
        ink = np.asarray(view) < 128
        assert ink.shape[0] == 64
        assert not ink[:, :8].any() and not ink[:, -8:].any()
        assert ink[:19].any() and ink[35:].any()
    inverted = word_views(Image.fromarray(255-a), 64, 1536)
    for normal, inverse in zip(views, inverted, strict=True):
        np.testing.assert_array_equal(normal, inverse)
