"""Small photo-pilot checks independent of OCR weights or project datasets."""
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("reportlab")
pytest.importorskip("pypdfium2")
from print_capture.pilots import photo_pilot as pilot


def test_white_point_ignores_restored_padding():
    image = np.full((100, 100), 255, np.uint8)
    image[40:60, 40:60] = 145
    image[45:55, 45:55] = 0
    row = dict(source_x=40, source_y=40, canvas_width_px=20, canvas_height_px=20)
    corrected = np.asarray(pilot.normalize_paper(Image.fromarray(image), row))
    assert corrected[42, 42] == 255
    assert corrected[50, 50] == 0
    assert corrected[0, 0] == 255
    assert image[42, 42] == 145


def test_sheet_id_and_qr_survive_projection():
    stream = BytesIO()
    pdf = pilot.canvas.Canvas(stream, pagesize=pilot.A4)
    pilot.header(pdf, "0123456789ab", 8, "Photo trial", "Test")
    pdf.showPage()
    pdf.save()
    stream.seek(0)
    with pilot.pdfium.PdfDocument(stream) as doc:
        for mode, image in pilot.simulated(doc[0]):
            if mode == "tilt":
                aligned, page, _ = pilot.align(image)
                assert page == "P008"
                assert (pilot.decode_page_qr(aligned) or pilot.decode_photo_qr(image, aligned)) == "RC1:0123456789ab:P008"
                return
    pytest.fail("Missing tilt case")


def test_comparison_refuses_mismatched_photos(tmp_path):
    for folder in ("results", "results_normalized"):
        path = tmp_path / folder
        path.mkdir()
        pilot.write_csv(path / "summary.csv", [dict(condition="daylight", file=folder+".jpg",
                        page="P008", grid="13x18", n=140, correct=138, micro_cer=.005)])
    with pytest.raises(ValueError, match="Capture lists differ"):
        pilot.compare(tmp_path, "results")


def test_manual_requires_matching_footer_and_cannot_override_qr(monkeypatch):
    from print_capture import __main__ as module
    monkeypatch.setattr(module, "decode_page_qr", lambda image: "")
    monkeypatch.setattr(module, "decode_photo_qr", lambda *args: "")
    verify = module.verify_identity
    with pytest.raises(ValueError, match="Unreadable"):
        verify(None, None, "abc", "P109")
    for wrong in ("abc:P101", "other:P109"):
        with pytest.raises(ValueError, match="disagrees"):
            verify(None, None, "abc", "P109", wrong)
    assert verify(None, None, "abc", "P109", "abc:P109").startswith("manual")
    monkeypatch.setattr(module, "decode_page_qr", lambda image: "RC1:other:P109")
    with pytest.raises(ValueError, match="conflicts"):
        verify(None, None, "abc", "P109", "abc:P109")


def test_large_qr_and_missing_corner():
    from print_capture import __main__ as module
    stream = BytesIO()
    pdf = pilot.canvas.Canvas(stream, pagesize=pilot.A4)
    pilot.header(pdf, "0123456789ab", 109, "Words", "Test", large=True)
    pdf.showPage()
    pdf.save()
    stream.seek(0)
    with pilot.pdfium.PdfDocument(stream) as doc:
        image = np.array(doc[0].render(scale=2).to_pil().convert("RGB"))
    aligned, page, _ = pilot.align(image)
    assert page == "P109"
    assert module.verify_identity(image, aligned, "0123456789ab", page) == "qr"
    assert all(region.size for region in module.qr_regions(aligned, margin=4))
    image[:120,:120] = 255
    with pytest.raises(ValueError, match="four distinct"):
        pilot.align(image)


def test_fallback_retries_after_standard_decode(monkeypatch):
    from print_capture import __main__ as module

    class Reader:
        def detectAndDecode(self, image):
            # Only the enhanced pass has an additional white border.
            expected = round(module.LARGE_QR[2]*module.SCALE)+40
            return ("RC1:test:P101" if image.shape[0]==expected else "", None, None)

    monkeypatch.setattr(module.cv2, "QRCodeDetector", Reader)
    aligned = np.zeros((3400,2400,3), dtype=np.uint8)
    assert module.decode_page_qr(aligned) == "RC1:test:P101"


def test_local_registration_tracks_print_shift_without_labels():
    from print_capture.registration import offsets
    from print_capture.__main__ import SCALE, cell_geometry
    image = np.full((1100,2400,3),255,np.uint8)
    rows = []
    for cell in range(1,37):
        row = dict(grid_cols=12,grid_rows=16,first_cell=1,band_rows=3,band_offset_pt=0,cell=cell)
        left,top,right,bottom = cell_geometry(row,cell)[0]
        x = round((left+right)*SCALE/2)+8
        y = round((top+bottom)*SCALE/2)-10
        image[y-40:y+40,x-36:x+36] = 0
        rows.append(row)
    assert np.allclose(offsets(image,rows),[8,-10],atol=1)


def test_ignore_only_tiny_spurious_tags(monkeypatch):
    from print_capture import __main__ as module
    image = np.full((3400,2400,3),255,np.uint8)
    tags = [np.float32([[(x*4,y*4),(x*4+100,y*4),(x*4+100,y*4+100),(x*4,y*4+100)]])
            for x,y in module.MARKERS]
    tags.append(tags[0]*.2+700)
    class FakeDetector:
        def detectMarkers(self, image):
            return tags, np.array([436,437,438,439,751]), []
    monkeypatch.setattr(module.cv2.aruco,"ArucoDetector",lambda dictionary, params: FakeDetector())
    assert module.align(image)[1] == "P110"
    tags[-1]=tags[0]+700
    with pytest.raises(ValueError,match="four distinct"):
        module.align(image)


def test_refinement_keeps_same_page_and_tolerance(monkeypatch):
    from print_capture import __main__ as module
    image = np.full((3400,2400,3),255,np.uint8)
    tags = [np.float32([[(x*4,y*4),(x*4+100,y*4),(x*4+100,y*4+100),(x*4,y*4+100)]])
            for x,y in module.MARKERS]
    bad = [c.copy() for c in tags]
    bad[0][0,0,0] += 20
    retry = [tags,636]
    class Detector:
        def __init__(self, dictionary, params):
            self.refined = params.cornerRefinementMethod == module.cv2.aruco.CORNER_REFINE_CONTOUR

        def detectMarkers(self, image):
            corners,start = retry if self.refined else (bad,636)
            return corners,np.arange(start,start+4),[]

    monkeypatch.setattr(module.cv2.aruco,"ArucoDetector",Detector)
    assert module.align(image)[1]=="P160"
    retry[0]=bad
    with pytest.raises(ValueError,match="markers disagree"):
        module.align(image)
    retry[:]=[tags,640]
    with pytest.raises(ValueError,match="disagree"):
        module.align(image)


def test_center_refinement_ignores_grid_speck():
    from print_capture.registration import refine_centered
    from print_capture.__main__ import SCALE, cell_geometry
    row = dict(grid_cols=16,grid_rows=22,first_cell=1,band_rows=22,band_offset_pt=0,cell=1)
    bounds = np.array(cell_geometry(row,1)[0])*SCALE
    x,y = np.rint(bounds[:2]).astype(int)
    cx,cy = np.rint((bounds[:2]+bounds[2:])/2).astype(int)
    im = np.full((600,500,3),255,np.uint8)
    im[cy-40:cy+40,cx-45:cx+45] = 0
    im[y:y+2,x:x+3] = 0
    delta = refine_centered(im,[row],np.zeros((1,2)))
    assert np.max(np.abs(delta)) <= .51
