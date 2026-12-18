"""Estimate local paper displacement using ink in the grid, without reference glyphs."""
import cv2
from PIL import Image
import numpy as np

from .__main__ import SCALE, cell_geometry


def offsets(aligned, rows):
    """Return per-cell shifts in aligned pixels. Applicable to centered, trimmed grids."""
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    boxes = np.array([cell_geometry(r,int(r["cell"]))[0] for r in rows])*SCALE
    centers = (boxes[:, :2]+boxes[:, 2:])/2
    sizes = boxes[:,2:]-boxes[:,:2]
    delta = centers[:,None]-centers[None,:]
    distance = np.sum((delta/SCALE)**2,axis=-1)
    shift = np.zeros_like(centers)
    for radius in (65,42,28):
        votes = []
        for center,size,offset in zip(centers,sizes,shift):
            x,y = np.rint(center+offset-size/2).astype(int)
            w,h = np.rint(size).astype(int)
            patch = gray[y:y+h,x:x+w]
            ink = patch < np.percentile(patch,90)*.65
            ys,xs = np.nonzero(ink)
            if len(xs)<20:
                votes.append(offset)
                continue
            # Ignore isolated pepper noise at the extremes.
            bounds = np.percentile([xs,ys],[.25,99.75],axis=1)
            votes.append(bounds.mean(axis=0)+[x+.5,y+.5]-center)
        weights = np.exp(-distance/(2*radius**2))
        votes = np.array(votes)
        mean = (weights @ votes)/weights.sum(axis=1,keepdims=True)
        weights /= 1+np.sum((votes-mean)**2,axis=1)/(2*SCALE)**2
        shift = (weights @ votes)/weights.sum(axis=1,keepdims=True)
        shift = np.clip(shift,-.35*sizes,.35*sizes)
    return shift


def translated(inverse, shift):
    matrix = np.eye(3)
    matrix[:2,2] = shift
    return inverse @ matrix


def refine_centered(aligned, rows, shifts):
    """Estimate residual displacement on individually centered trimmed cells."""
    gray = cv2.cvtColor(aligned,cv2.COLOR_BGR2GRAY)
    refined = shifts.copy()
    for i,(row,shift) in enumerate(zip(rows,shifts,strict=True)):
        box = np.array(cell_geometry(row,int(row["cell"]))[0])*SCALE
        center = (box[:2]+box[2:])/2+shift
        half = (box[2:]-box[:2])/2
        x,y = np.rint(center-half).astype(int)
        right,bottom = np.rint(center+half).astype(int)
        patch = gray[y:bottom,x:right]
        # Ignore light grid lines and isolated camera noise. A narrow tail
        # or detached upper mark may be only a few pixels wide.
        mask = (patch < .56*np.percentile(patch,90)).astype(np.uint8)
        n,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
        valid = stats[:,cv2.CC_STAT_AREA] >= 5
        # Tiny fragments touching the boundary can come from a printed grid
        # intersection. Retain equally small marks inside the cell.
        left,top,w,h,area = stats.T
        border = (left==0)|(top==0)|(left+w==patch.shape[1])|(top+h==patch.shape[0])
        valid &= ~(border & (area<20))
        valid[0] = False
        ys,xs = np.nonzero(valid[labels])
        if len(xs)<30:
            continue
        mid = np.array([(xs.min()+xs.max()+1)/2+x,(ys.min()+ys.max()+1)/2+y])
        delta = mid-center
        if np.all(np.abs(delta) < half*.30):
            refined[i] += delta
    return refined


def normalize_paper(image, row):
    """Estimate the white point inside the printed patch, excluding restored margins."""
    gray = np.asarray(image)
    x, y, w, h = (int(row[k]) for k in
                  ("source_x", "source_y", "canvas_width_px", "canvas_height_px"))
    white = float(np.percentile(gray[y:y+h, x:x+w], 80))
    if white >= 248 or white < 40:
        return image
    lut = np.minimum(255, np.arange(256)*255/white).round().astype(np.uint8)
    return Image.fromarray(cv2.LUT(gray, lut))
