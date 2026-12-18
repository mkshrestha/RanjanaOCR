"""Reproducible training-only photo augmentations. Run as python -m print_capture.photo_training pilot|pack."""
import argparse
import csv
import hashlib
import random
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / 'outputs/photographed/characters/capture1'
OUT = ROOT / 'outputs/photographed/characters'
KINDS = ('tone', 'focus', 'angle', 'shadow')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sources():
    rows = read(PACKET/'capture1_train_all.csv')
    manifest = {(r['page_id'], r['cell']): r for r in read(PACKET/'print_manifest.csv')}
    seen = set()
    for r in rows:
        key = r['page_id'], r['cell']
        m = manifest[key]
        if key in seen or r['split'] != 'train' or any(r[k]!=m[k] for k in
                ('label','source_text','unit_id','font_id','size','review')):
            raise ValueError(key)
        seen.add(key)
        r['family'] = m['family']
    if len(seen)!=3738 or seen!=manifest.keys():
        raise ValueError('Incomplete capture')
    return rows


def load(r):
    with Image.open(PACKET/r['image_path']) as im:
        return np.array(im.convert('L'))


def augment(a, kind, strength, key):
    rng = np.random.default_rng(int(hashlib.sha256((key+kind).encode()).hexdigest()[:16],16))
    h,w = a.shape
    s = strength * rng.uniform(.7,1)
    x = a.astype(np.float32)
    if kind=='tone':
        gamma = 1.45**(rng.choice([-1,1])*s)
        x = 255*(x/255)**gamma * (1-.05*s)
    elif kind=='focus':
        blur = cv2.GaussianBlur(a,(0,0),.65*s)
        ok, buf = cv2.imencode('.jpg',blur,[cv2.IMWRITE_JPEG_QUALITY,round(100-28*s)])
        if not ok:
            raise ValueError(key)
        x = cv2.imdecode(buf,0)
    elif kind=='angle':
        corners = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
        rot = cv2.getRotationMatrix2D((w/2,h/2),rng.choice([-1,1])*3*s,1)
        dst = corners@rot[:,:2].T + rot[:,2] + rng.uniform(-1,1,(4,2))*min(h,w)*.018*s
        matrix = cv2.getPerspectiveTransform(corners,dst.astype(np.float32))
        y0,x0 = np.where(a<180)
        pts = cv2.perspectiveTransform(np.float32([np.column_stack((x0,y0))]),matrix)[0]
        if np.any(pts<1) or np.any(pts>[w-2,h-2]):
            center = np.array([(w-1)/2,(h-1)/2])
            scale = np.min((center-2)/np.maximum(1,np.max(abs(pts-center),axis=0)))
            tx,ty = center*(1-scale)
            matrix = np.array([[scale,0,tx],[0,scale,ty],[0,0,1]]) @ matrix
            fitted = cv2.perspectiveTransform(np.float32([np.column_stack((x0,y0))]),matrix)[0]
            if np.any(fitted<1) or np.any(fitted>[w-2,h-2]):
                raise ValueError(key)
        x = cv2.warpPerspective(a,matrix,(w,h),borderValue=255)
    elif kind=='shadow':
        y,u = np.ogrid[-1:1:complex(h),-1:1:complex(w)]
        theta = rng.uniform(0,2*np.pi)
        shade = .5+.5*np.tanh(2*(np.sin(theta)*y+np.cos(theta)*u))
        x = x*(1-.22*s*shade)+rng.normal(0,4*s,a.shape)
    else:
        raise ValueError(kind)
    out = np.clip(np.rint(x),0,255).astype('uint8')
    if out.min()>=150 or np.array_equal(out,a):
        raise ValueError('Blank or unchanged: '+key)
    return out


def pilot(rows):
    from .reader import reader
    import torch
    torch.set_num_threads(4)
    predict = reader()
    d = ROOT/'outputs/photographed/characters/augmentation_study'
    d.mkdir(parents=True,exist_ok=True)
    groups = defaultdict(list)
    for r in rows:
        groups[r['size'],r['font_id'],r['family']].append(r)
    rng = random.Random(42)
    sample = []
    for size in ('large','medium','small'):
        for font in ('F001','F002'):
            pool = [r for r in rows if (r['size'],r['font_id'])==(size,font)]
            chosen = []
            for k,g in sorted(groups.items()):
                if k[:2]==(size,font):
                    chosen.extend(rng.sample(g,min(3,len(g))))
            sample.extend(chosen+rng.sample([r for r in pool if r not in chosen],30-len(chosen)))
    images = [load(r) for r in sample]
    sheet = Image.new('L',(13*100,13*90),255)
    draw = ImageDraw.Draw(sheet)
    summary = []
    for col,(kind,s) in enumerate([('base',0)]+[(k,s) for k in KINDS for s in (.6,1,1.5)]):
        name = f'{kind}_{s}'
        batch = [Image.fromarray(a if not s else augment(a,kind,s,r['image_path'])) for a,r in zip(images,sample)]
        draw.text((col*100,60),name,fill=0)
        for j,im in enumerate(batch[::15],1):

            thumb = im.copy()
            thumb.thumbnail((98,88))
            sheet.paste(thumb,(col*100,j*90))
        result = predict(batch)
        for r,t in zip(sample,result,strict=True):
            r[name] = t
        stats = dict(setting=name,total=len(sample),correct=sum(r[name]==r['label'] for r in sample),
                     lost=sum(r['base_0']==r['label']!=r[name] for r in sample),
                     gained=sum(r['base_0']!=r['label']==r[name] for r in sample))
        summary.append(stats)
        print(stats,flush=True)
    write(d/'summary.csv',summary)
    write(d/'predictions.csv',sample)
    sheet.save(d/'preview.png')



STRENGTH = dict(tone=1, focus=1, angle=.6, shadow=.6)


def pack(rows):
    import io
    OUT.mkdir(parents=True,exist_ok=True)
    target = OUT/'capture1_train.zip'
    temp = target.with_suffix('.partial')
    if target.exists():
        raise FileExistsError(target)
    labels = []
    with zipfile.ZipFile(temp,'w') as z:
        for i,r in enumerate(rows):
            a = load(r)
            for kind in ('original',*KINDS):
                path = 'images/'+Path(r['image_path']).stem+'_'+kind+'.png'
                if kind=='original':
                    data = (PACKET/r['image_path']).read_bytes()
                else:
                    b = augment(a,kind,STRENGTH[kind],r['image_path'])
                    ok,buf = cv2.imencode('.png',b)
                    if not ok:
                        raise ValueError(path)
                    data = buf.tobytes()
                z.writestr(path,data)
                labels.append(dict(r,image_path=path,unit_type='character',variant=kind,
                                   strength=STRENGTH.get(kind,0),sha256=hashlib.sha256(data).hexdigest()))
            if i%500==0:
                print(i,flush=True)
        text = io.StringIO(newline='')
        w = csv.DictWriter(text,fieldnames=list(labels[0]))
        w.writeheader()
        w.writerows(labels)
        z.writestr('labels.csv',text.getvalue(),compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp) as z:
        saved = list(csv.DictReader(io.StringIO(z.read('labels.csv').decode())))
        if len(saved)!=18690 or len(set(z.namelist()))!=18691:
            raise ValueError('Missing or duplicate files')
        for i,r in enumerate(saved):
            data = z.read(r['image_path'])
            if hashlib.sha256(data).hexdigest()!=r['sha256'] or r['label']!=rows[i//5]['label']:
                raise ValueError(r)
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                if i%5==0:
                    size = im.size
                elif im.size!=size:
                    raise ValueError(r)
    temp.rename(target)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix('.sha256').write_text(digest+'  '+target.name+'\n',encoding='ascii')
    print(target,target.stat().st_size,digest)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['pilot','pack'])
    args = parser.parse_args()
    (pilot if args.action=='pilot' else pack)(sources())
