"""Single-column Ranjana page layout, independent of the recognition model."""
from dataclasses import dataclass
import cv2
import numpy as np
from PIL import Image
from utils.image import flatten_to_rgb, ensure_light_background


@dataclass
class Region:
    line: int
    paragraph: int
    box: tuple
    image: Image.Image
    headline: int
    punctuation: str = ""
    suffix: str = ""
    prefix: str = ""
    boundary_review: bool = False
    join_next: bool = False


def _detach_accents(mask, labels, stats, heads, unit):
    """Cut thin joins from a descending tail to a compact mark above the next headline."""
    changed = False
    for upper, lower in zip(heads, heads[1:]):
        cut = upper + round(unit)
        if not .24*unit <= lower-cut <= .58*unit:
            continue
        bottom = stats[:,1] + stats[:,3]
        candidates = np.flatnonzero((stats[:,1] <= upper+.25*unit)
                                    & (bottom >= lower-.13*unit) & (bottom <= lower+1))
        for k in candidates:
            x, _, w, _, _ = stats[k]
            part = labels[cut:lower,x:x+w] == k
            _, _, mw, mh = cv2.boundingRect(part.astype(np.uint8))
            if (.19*unit <= mw <= .66*unit and mh >= .23*unit
                    and 0 < part[0].sum() <= max(3,.12*unit)
                    and part.sum() >= .025*unit**2):
                mask[cut,x:x+w][part[0]] = 0
                changed = True
    if changed:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    return labels, stats


def _edge_marks(ink, headline, unit):
    """Isolate small punctuation components without erasing adjacent diagonal tails."""
    _, ids, stats, _ = cv2.connectedComponentsWithStats(ink)
    marks = []
    for k,(x,y,w,h,area) in enumerate(stats[1:],1):
        if w <= .22*unit and h <= .38*unit and area >= .008*unit**2:
            marks.append((k,x,y-headline,w,h))
    prefix = suffix = ""
    standalone = ""
    uncertain = False
    for k,x,y,w,h in marks:
        if x == 0 and -.12*unit < y < .05*unit and h <= .22*unit:
            uncertain = True
        if .07*unit < y < .28*unit and h < .21*unit:
            for m,b,c,_,d in marks:
                if abs(b-x)<.09*unit and .38*unit<c<.61*unit:
                    sym = ";" if d>.22*unit else ":"
                    rest = (ink>0) & (ids!=k) & (ids!=m)
                    if not rest.any():
                        return "", "", sym, False
                    if not rest[:headline+round(.45*unit),x:].any():
                        ink[(ids==k)|(ids==m)] = 0
                        suffix = sym
        if -.14*unit<y<.05*unit and .22*unit<h<.37*unit:
            if x==0 and ink[:,w:].any():
                prefix = "'"
                ink[ids==k] = 0
                # A second slanted opening stroke may touch the first letter.
                if h<.30*unit:
                    top = ink[headline:headline+max(1,round(.09*unit))]
                    spans = np.flatnonzero(top.any(0))
                    breaks = np.flatnonzero(np.diff(spans)>1)
                    if len(breaks) and spans[breaks[0]]-spans[0]<.19*unit:
                        end = spans[breaks[0]]+1
                        if not ink[headline+h:, :end].any():
                            ink[:headline+h,:end] = 0
                            prefix = "“"
                            uncertain = True
            elif x>.23*unit and not ink[:headline+round(.55*unit),x+w:].any():
                suffix = "'"
                ink[ids==k] = 0
        if x==0 and .48*unit<y<.68*unit and .23*unit<h<.4*unit and ink[:,w:].any():
            prefix = ","
            ink[ids==k] = 0
    # A narrow vertical stroke with a separated dot differs from a continuous danda.
    x,y,w,h = cv2.boundingRect(ink)
    if w < .25*unit and h>.75*unit and (ink[y:y+h].sum(1)==0).any():
        standalone = "!"
    return prefix, suffix, standalone, uncertain


def _deskew(gray):
    # Maximize row concentration. Long horizontal headlines give a strong peak.
    small = cv2.resize(gray, (min(1250, gray.shape[1]), max(1, round(gray.shape[0]*min(1,1250/gray.shape[1])))),
                       interpolation=cv2.INTER_AREA)
    ys, xs = np.where(small < 145)
    if len(xs) < 50:
        return gray, 0.
    step = max(1, len(xs)//80000)
    xs, ys = xs[::step], ys[::step]

    def score(a):
        rows = np.rint(ys - xs*np.tan(np.deg2rad(a))).astype(int)
        counts = np.bincount(rows-rows.min()).astype(float)
        return counts @ counts

    coarse = max(range(-7, 8), key=score)
    angle = max((coarse+i/10 for i in range(-5,6)), key=score)
    if not angle or score(angle) < score(0)*1.035:
        return gray, 0.
    h, w = gray.shape
    matrix = cv2.getRotationMatrix2D((w/2,h/2), angle, 1.)
    size = np.ceil(abs(matrix[:,:2]) @ [w,h]).astype(int)
    matrix[:,2] += (size-[w,h])/2
    return cv2.warpAffine(gray, matrix, tuple(size), borderValue=255), angle


def _headlines(mask, unit):
    # Find dense text bodies before locating their top stroke. This keeps
    # detached accents and the long lower diagonals from becoming lines.
    profile = mask.sum(1).astype(float)
    n = max(2,round(.58*unit))
    mass = np.convolve(profile, np.ones(n), mode="same")
    peaks = cv2.dilate(mass[:,None], np.ones((2*round(.46*unit)+1,1),np.uint8)).ravel()
    candidates = np.flatnonzero((mass == peaks) & (mass > .13*unit**2))
    heads = []
    for center in candidates:
        a = max(0,center-round(.55*unit))
        band = profile[a:center+1]
        top = a+int(np.argmax(band >= .72*band.max()))
        if not heads or top-heads[-1] > .7*unit:
            heads.append(int(top))
    return heads


def segment(image):
    gray = ensure_light_background(np.asarray(flatten_to_rgb(image).convert("L")))
    if min(gray.shape)<12 or max(gray.shape)>12000:
        raise ValueError("Choose a page with readable, upright text.")
    lo, hi = np.percentile(gray,[.1,95])
    if hi-lo < 30:
        raise ValueError("No readable text found. Check page contrast.")
    gray = np.clip((gray.astype(np.float32)-lo)*(255/(hi-lo)),0,255).astype(np.uint8)
    gray, angle = _deskew(gray)
    mask = (gray<150).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats)>60000:
        raise ValueError("Too much detail. Try a cleaner scan.")
    areas = stats[1:,4]
    heights = stats[1:,3]
    valid = (heights>=6) & (heights<min(600,len(gray)*.95)) & (areas>=15)
    if not valid.any():
        raise ValueError("No text lines detected.")
    # Weight by ink to downweight speckles and small diacritics.
    order = np.argsort(heights[valid])
    cum = areas[valid][order].cumsum()
    unit = float(heights[valid][order[np.searchsorted(cum,cum[-1]*.5)]])
    mask[stats[labels,4] < max(2, unit**2*.001)] = 0
    heads = _headlines(mask, unit)
    if not heads or len(heads)>150:
        raise ValueError("Could not isolate lines. Use a clean, single-column page.")
    labels, stats = _detach_accents(mask, labels, stats, heads, unit)
    pitch = np.median(np.diff(heads)) if len(heads)>2 else 1.45*unit
    regions = []
    paragraph = 1
    mid = stats[:,1]+stats[:,3]/2
    # Broad subjoined vowels sit lower than the narrow accents above the next row.
    mid -= np.where((stats[:,2]>.38*unit) & (stats[:,3]<.36*unit),.17*unit,0)
    tall = stats[:,3] > 1.55*unit
    for i, y in enumerate(heads):
        if i and y-heads[i-1] > min(pitch*1.55,2.1*unit):
            paragraph += 1
        # A line can overlap the previous line vertically. Use component
        # centers for detached marks, with a hard cut for touching lines.
        start = max(0, y-round(.63*unit))
        end = min(len(gray), y+round(1.22*unit))
        ids = labels[start:end]
        keep = (mid>=y-.52*unit) & (mid<y+1.13*unit)
        if i:
            keep &= mid >= min(y-.26*unit, heads[i-1]+.91*unit)
        if i+1<len(heads):
            keep &= mid < min(heads[i+1]-.26*unit, y+.91*unit)
        rows = np.arange(start,end)[:,None]
        split = (rows >= (heads[i-1]+unit if i else 0)) & (rows < y+unit)
        line = mask[start:end] * np.where(tall[ids],split,keep[ids])
        body = line[y-start:y-start+max(1,round(.65*unit))]
        # Separate standalone short horizontal dashes between words.
        dashes = []
        for idx in np.unique(ids[y-start:y-start+len(body)][body>0]):
            dx,dy,dw,dh,_ = map(int,stats[idx])
            if (.3*unit < dw < .65*unit and dw>3*dh and .21*unit<dy-y<.50*unit
                    and body[:,dx:dx+dw].sum(0).max()<=dh):
                dashes.append((dx,dx+dw))
                line[ids==idx] = 0
        cols = np.flatnonzero(body.any(0))
        if not len(cols):
            continue
        groups = np.split(cols,np.flatnonzero(np.diff(cols) > .40*unit)+1)
        for j, group in enumerate(groups):
            left, right = int(group[0]), int(group[-1])+1
            # Leave extra room on the right for sloping strokes.
            x0 = max(0,left-round(.20*unit), int(groups[j-1][-1])+1 if j else 0)
            x1 = min(line.shape[1],right+round(.55*unit),
                     int(groups[j+1][0])-round(.12*unit) if j+1<len(groups) else line.shape[1])
            ink = line[:,x0:x1].copy()
            if j:
                # Discard intruding tails that originate in the previous word.
                origins = stats[ids[:,x0:x1],0]
                ink[origins < x0] = 0
            x,t,w,h = cv2.boundingRect(ink)
            if h < .25*unit or ink.sum() < .023*unit**2:
                continue
            box = (x0+x,start+t,w,h)
            prefix, suffix, punctuation, uncertain = _edge_marks(ink[t:t+h,x:x+w],y-start-t,unit)
            x,t,w,h = cv2.boundingRect(ink)
            if not w:
                continue
            stem = ink[y-start:y-start+round(.58*unit)]
            if not punctuation and cv2.boundingRect(stem)[2] < unit*.28 and h>.65*unit:
                punctuation = "।"
            join_next = False
            next_left = int(groups[j+1][0]) if j+1<len(groups) else line.shape[1]
            for dx, end_dash in dashes:
                if right <= dx < next_left:
                    suffix = "-"
                    join_next = next_left-end_dash < .40*unit
                    box = (box[0],box[1],max(box[2],end_dash-box[0]),box[3])
            # A question mark has an isolated dot below a thin curved stroke.
            if not punctuation and w<unit and h>.8*unit:
                band = ink[t:t+h,x:x+round(.63*unit)]
                if ((band[round(.70*h):round(.87*h)].sum(1)==0).any()
                        and band[round(.9*h):].sum()>unit*.25 and band.mean()<.32):
                    punctuation = "?"
            # Split a trailing comma or hyphen from the word for inference.
            gaps = np.flatnonzero(np.diff(group) >= .18*unit)
            cut = w
            if len(gaps) and not punctuation and not suffix:
                k = gaps[-1]
                tip = int(group[k+1])-x0
                tail = ink[:,tip:]
                _,ty,tw,th = cv2.boundingRect(tail)
                if 0<tw<.48*unit and th<.45*unit and tip>x:
                    suffix = "," if ty+start>y+.45*unit else "-"
                    cut = tip-x
            patch = np.where(cv2.dilate(ink,np.ones((3,3),np.uint8)),gray[start:end,x0:x1],255)
            crop = Image.fromarray(np.pad(patch[t:t+h,x:x+cut],3,constant_values=255))
            regions.append(Region(i+1,paragraph,box,crop,y-start-t+3,punctuation,suffix,prefix,uncertain,join_next))
            if len(regions)>500:
                raise ValueError("More than 500 regions. Split the page into smaller sections.")
    if not regions:
        raise ValueError("No words found. Try a clearer page.")
    return gray, angle, regions

def read_regions(regions, model, state, device):
    """Batch similar widths and pool the same scale candidates as Word mode."""
    from collections import defaultdict
    from math import exp
    import torch
    from models.crnn.data import _prepare_image
    from models.crnn.decoding import greedy_decode
    from web_demo.word_crops import word_views

    cfg = state["config"]
    height, width = int(cfg["image_height"]), int(cfg["max_width"])
    scores = [defaultdict(float) for _ in regions]
    # Keep memory bounded even on dense pages.
    for offset in range(0,len(regions),48):
        views = [(i,v) for i,r in enumerate(regions[offset:offset+48],offset)
                 if not r.punctuation for v in word_views(r.image,height,width,headline=r.headline)]
        views.sort(key=lambda item:item[1].width)
        while views:
            last = views[-1][1].width
            chunk = []
            while views and len(chunk)<max(1,min(16,4096//last)) and views[-1][1].width>=last-8:
                chunk.append(views.pop())
            tensors = [_prepare_image(v,height,width,cfg["clahe"],cfg["clahe_clip_limit"],
                                      tuple(cfg["clahe_grid_size"])) for _,v in chunk]
            batch = torch.stack([torch.nn.functional.pad(t,(0,last-t.shape[-1]),value=1) for t in tensors])
            lengths = model.output_lengths(torch.tensor([t.shape[-1] for t in tensors]))
            logits = model(batch.to(device)).float().cpu()
            texts = greedy_decode(logits,state["vocabulary"],lengths)
            weights = logits.log_softmax(-1).amax(-1)
            for (i,_),text,row,n in zip(chunk,texts,weights,lengths):
                if text:
                    scores[i][text] += exp(row[:n].sum().item())
    return [(r.punctuation or max(s,key=s.get,default="□"), not r.punctuation and
             (not s or max(s.values()) < .75*sum(s.values()))) for r,s in zip(regions,scores)]
