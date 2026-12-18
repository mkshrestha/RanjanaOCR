"""Integration test for a generated balanced packet, without real phone photos."""
import argparse
import csv
import hashlib

import pytest

pdfium = pytest.importorskip("pypdfium2")
pytest.importorskip("reportlab")
pytest.importorskip("scipy")
from print_capture.characters import DEST, ROOT, records
from print_capture.__main__ import recover

pytestmark = pytest.mark.skipif(not (DEST/"print.pdf").exists(), reason="Generate the character packet first")


def test_balanced_inventory():
    for line in (DEST/"sha256.txt").read_text().splitlines():
        digest, filename = line.split("  ")
        assert hashlib.sha256((DEST/filename).read_bytes()).hexdigest() == digest
    entries = list(records(DEST/"print_manifest.csv"))
    ref = {r["word_id"]:r for r in records(ROOT/"datasets/vocabulary/characters.csv")}
    assert len(entries) == 3738
    assert {(r["unit_id"],r["font_id"]) for r in entries} == {
        (u,f) for u in ref for f in ("F001","F002")}
    assert {r["unit_id"] for r in entries if r["size"]=="medium"} == set(ref)
    assert len({(r["page_id"],r["unit_id"]) for r in entries})==3738
    assert len({(r["page_id"],r["cell"]) for r in entries})==3738
    for r in entries:
        assert all(ref[r["unit_id"]][key]==r[key] for key in ("source_text","label"))
        if r["size"]=="small":
            assert not r["review"] and r["protected"]=="0"
            assert float(r["short_px"])>=20 and float(r["retention"])>.85
    for size,n in [("large",374),("medium",1121),("small",374)]:
        for font in ("F001","F002"):
            assert sum(r["size"]==size and r["font_id"]==font for r in entries)==n


@pytest.mark.parametrize("index",range(16))
def test_export_matches_manifest(tmp_path,index):
    src = tmp_path/"photo.jpg"
    dest = tmp_path/"recovered"
    with pdfium.PdfDocument(DEST/"print.pdf") as doc:
        doc[index].render(scale=2.5).to_pil().convert("RGB").save(src,quality=90)
    manifest = DEST/"print_manifest.csv"
    recover(argparse.Namespace(image=src,output=dest,register=True,normalize=True,
                               capture_type="photo",manifest=manifest,export=True))
    expected = {r["cell"]:r for r in records(manifest) if r["page_id"]==f"P{151+index:03}"}
    seen = set()
    for file in ["scan_labels.csv","review_labels.csv"]:
        if not (dest/file).exists():
            continue
        for row in records(dest/file):
            assert bool(row["review"])==(file=="review_labels.csv")
            assert row["cell"] not in seen
            assert (dest/row["image_path"]).is_file()
            seen.add(row["cell"])
            assert all(row[k]==v for k,v in expected[row["cell"]].items())
    assert seen==set(expected)
