"""Shared sheet drawing and geometry."""
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .__main__ import (WIDTH, HEIGHT, MARKERS, MARKER_SIZE, DICTIONARY,
                       QR_X, QR_Y, QR_SIZE, LARGE_QR, draw_image, box)

ROOT = Path(__file__).resolve().parents[1]
GRIDS = [(6,8), (10,14), (12,16), (14,20), (16,22), (18,25)]
SEED = 42


def header(pdf, packet, page, title, caption, large=False):
    for i,(x,y) in enumerate(MARKERS):
        marker = cv2.aruco.generateImageMarker(DICTIONARY, (page-1)*4+i, 140)
        draw_image(pdf, Image.fromarray(marker), x,y,MARKER_SIZE,MARKER_SIZE)
    qr = cv2.QRCodeEncoder_create().encode(f"RC1:{packet}:P{page:03}")
    x,y,size = LARGE_QR if large else (QR_X, QR_Y, QR_SIZE)
    draw_image(pdf,Image.fromarray(np.pad(qr,2 if large else 4,constant_values=255)),x,y,size,size)
    pdf.setFont("Helvetica-Bold",14)
    pdf.drawString(74,HEIGHT-34,title)
    pdf.setFont("Helvetica",9)
    pdf.drawString(74,HEIGHT-50,caption)
    pdf.setFont("Helvetica",8)
    identifier = f"{packet}:P{page:03}" if large else f"P{page:03}    /    {packet}"
    pdf.drawCentredString(WIDTH/2,35,f"{identifier}      |      A4 at 100%      |      Keep all four corner markers visible")


def band(pdf, packet, page, cols, rows, count, offset, first, samples, manifest, *, order=None):
    n = cols*count
    if order is None:
        order = list(range(n))
        random.Random(SEED+n).shuffle(order)
    elif not 0 < len(order) <= n:
        raise ValueError("Invalid number of occupied cells")
    for i, sample_id in enumerate(order):
        row, glyph, trim, ink_h = samples[sample_id]
        x1,y1,x2,y2 = box(i,0,cols,rows)
        y1 += offset
        y2 += offset
        pdf.setLineWidth(.25)
        pdf.setStrokeGray(.78)
        pdf.rect(x1,HEIGHT-y2,x2-x1,y2-y1)
        if (cols,rows)==GRIDS[0]:
            printed, ox, oy = glyph, 0, 0
            scale = float(row["canvas_height_pt"])/glyph.height
        else:
            printed = glyph.crop(trim)
            ox,oy = trim[:2]
            pad = max(1.7, min(x2-x1,y2-y1)*.065)
            scale = min((x2-x1-2*pad)/printed.width,(y2-y1-2*pad)/printed.height)
        w,h = printed.width*scale, printed.height*scale
        x,y = (x1+x2-w)/2,(y1+y2-h)/2
        draw_image(pdf, printed,x,y,w,h)
        manifest.append(dict(packet=packet,page_id=f"P{page:03}",cell=first+i,
            row=i//cols+1,column=i%cols+1,grid_cols=cols,grid_rows=rows,
            first_cell=first,band_rows=count,band_offset_pt=round(offset,6),
            sample=sample_id+1,ink_mm=round(ink_h*scale*25.4/72,3),
            **{k:row[k] for k in ("unit_id","font_id","label","original_image")},
            canvas_x_pt=round(x,6),canvas_y_pt=round(y,6),canvas_width_pt=round(w,6),
            canvas_height_pt=round(h,6),canvas_width_px=printed.width,canvas_height_px=printed.height,
            source_width=glyph.width,source_height=glyph.height,source_x=ox,source_y=oy))
