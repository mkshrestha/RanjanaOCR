import csv
import hashlib
import io
import sys
from pathlib import Path

import pytest
from PIL import Image
from models import photo_data as photo


def capture(split, variants):
    rows, images = [], {}
    for i,variant in enumerate(variants):
        data = io.BytesIO()
        Image.new("L", (32,32), i+(80 if split=="validation" else 10)).save(data,format="PNG")
        name = f"images/{variant}.png"
        images[name] = data.getvalue()
        rows.append(dict(image_path=name, label="ka", source_text="क", unit_id="C000001",
                         font_id="F001", page_id="P151", cell="1", review="", split=split,
                         unit_type="character",variant=variant,sha256=hashlib.sha256(images[name]).hexdigest()))
    return rows, images


def test_capture_integrity():
    tr, a = capture("train", sorted(photo.VARIANTS))
    val, b = capture("validation", ["original"])
    def check():
        photo.match((tr,a.__getitem__),(val,b.__getitem__),1)
    check()
    val[0]["label"]="ga"
    with pytest.raises(ValueError,match="positions"):
        check()
    val[0]["label"]="ka"
    val[0]["variant"]="tone"
    with pytest.raises(ValueError,match="assignment"):
        check()
    val[0]["variant"]="original"
    b.update(a)
    with pytest.raises(ValueError,match="checksum"):
        check()
    val[0]["sha256"]=hashlib.sha256(b["images/original.png"]).hexdigest()
    with pytest.raises(ValueError,match="reused"):
        check()


def test_missing_validation(tmp_path):
    with pytest.raises(FileNotFoundError,match="capture2_validation"):
        photo.manifest(tmp_path)


def test_matched_loaders(tmp_path,monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from models.crnn.data import load_samples, load_split_manifest
    from models.trocr.train import load_comparison_rows, parse_args
    from models.crnn.train import parse_args as crnn_args
    real_match=photo.match
    monkeypatch.setattr(photo,"match",lambda a,b:real_match(a,b,1))
    for split, variants, folder in [('train',sorted(photo.VARIANTS),'capture1_train'),
                                    ('validation',['original'],'capture2_validation')]:
        rows,images=capture(split,variants)
        base=tmp_path/photo.BASE/folder
        (base/'images').mkdir(parents=True)
        for name,data in images.items():
            (base/name).write_bytes(data)
        with (base/'labels.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    path=photo.manifest(tmp_path)
    assert photo.manifest(tmp_path)==path
    samples=load_samples(path,path)
    assignments=load_split_manifest(path,samples,character_holdout=True)
    flags=['train','--dataset','photographed','--stage','characters']
    monkeypatch.setattr(sys,'argv',flags)
    assert crnn_args().dataset=='photographed'
    monkeypatch.setattr(sys,'argv',flags+['--config','configs/trocr_optimized.json'])
    args=parse_args()
    assert args.output_dir=='outputs/photographed/trocr/stage1_characters'
    assert args.extend_iast_vocab and args.dynamic_padding
    args.labels_csv=args.metadata_csv=path
    train,val=load_comparison_rows(args,tmp_path,path)
    assert (len(train),len(val))==(5,1)
    for name,rows in [('train',train),('validation',val)]:
        assert rows==[(s.image_path,s.label) for s in samples if assignments[s.image_path]==name]

def test_deferred_training_and_replay(tmp_path,monkeypatch):
    torch=pytest.importorskip("torch")
    from models.crnn import train
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    torch.set_num_threads(2)
    original=photo.check_capture
    monkeypatch.setattr(photo,"check_capture",lambda rows,split,reader,*args: original(rows,split,reader,1))
    def put(folder,split,variants):
        rows,images=capture(split,variants)
        base=tmp_path/photo.BASE/folder
        (base/'images').mkdir(parents=True)
        for name,data in images.items():
            (base/name).write_bytes(data)
        with (base/'labels.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    put('capture1_train','train',sorted(photo.VARIANTS))
    def run(*flags):
        monkeypatch.setattr(sys,'argv',['train','--project-root',str(tmp_path),'--dataset','photographed',
                                      '--stage','characters','--epochs','6',*flags])
        train.main()
    monkeypatch.setattr(train,'_save_curves',lambda *a:None)
    run('--defer-validation')
    output=tmp_path/'outputs/photographed/crnn'
    pending=output/'stage1_characters_pending'
    assert len(list(pending.glob('epoch-*.pt')))==5
    assert not (pending/'best.pt').exists()
    put('capture2_validation','validation',['original'])
    run('--replay-from',str(pending))
    run('--output-dir',str(tmp_path/'control'))
    def last(folder):
        return torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
    a=last(output/'stage1_characters')
    b=last(tmp_path/'control')
    assert len(a['history'])==6
    assert all(torch.equal(v,b['model_state'][k]) for k,v in a['model_state'].items())
