"""Create a self-contained Acer transfer using an existing CRNN environment."""
from pathlib import Path
import zipfile
import csv
import hashlib
import io
from models.photo_data import BASE, verify_zip, match

ROOT = Path(__file__).resolve().parents[1]
START = """from pathlib import Path
import os
import sys
import torch
from models.crnn import train

if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Check the Acer PyTorch environment.')
    print(torch.cuda.get_device_name(0), torch.ones(1, device='cuda').item())
    resume = sys.argv[1:] == ['--resume']
    if sys.argv[1:] and not resume:
        raise SystemExit('Use start.py or start.py --resume')
    sys.argv = ['train', '--stage', 'characters', '--dataset', 'photographed',
                '--epochs', '50']
    if resume:
        sys.argv.extend(['--resume-from', 'outputs/photographed/crnn/stage1_characters/last.pt'])
    train.main()
"""


def build():
    source = ROOT / BASE / "capture1_train.zip"
    target = ROOT / "outputs" / "transfers" / "Acer_CRNN_B_50.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    validation = ROOT / BASE / "capture2_validation.zip"
    for path in (source,validation):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=path.with_suffix(".sha256").read_text().split()[0]:
            raise ValueError(path)
    rows=verify_zip(source)
    with zipfile.ZipFile(source) as tr, zipfile.ZipFile(validation) as val:
        valid=list(csv.DictReader(io.StringIO(val.read("labels.csv").decode("utf-8-sig"))))
        match((rows,tr.read),(valid,val.read))
        flagged={(r["page_id"],r["cell"]) for r in valid if int(r["quality_flag"])}
        with (ROOT/BASE/"capture2/reviewed.csv").open(encoding="utf8") as review:
            reviewed={(r["page_id"],r["cell"]) for r in csv.DictReader(review) if r["decision"]=="retain"}
        if flagged != reviewed:
            raise ValueError("Review flagged crops before transfer")
    paths = ["configs/crnn.json", "models/__init__.py", "models/photo_data.py",
             "models/trocr/__init__.py", "models/trocr/dataset.py", "models/trocr/preprocessing.py",
             "evaluation/__init__.py", "evaluation/metrics.py"]
    for folder in ["models/crnn", "utils"]:
        paths.extend(p.relative_to(ROOT).as_posix() for p in (ROOT/folder).glob("*.py"))
    with zipfile.ZipFile(target, "x") as bundle:
        for path in paths:
            bundle.write(ROOT/path,path)
        bundle.writestr("start.py",START)
        for path in (source,validation):
            with zipfile.ZipFile(path) as data:
                for name in data.namelist():
                    bundle.writestr((BASE/path.stem/name).as_posix(),data.read(name))
    with zipfile.ZipFile(target) as bundle:
        if bundle.testzip() is not None:
            raise ValueError("Bundle failed verification")
        print(target, target.stat().st_size, len(bundle.namelist()))
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix(".sha256").write_text(digest+"  "+target.name+"\n")
    print(digest)


if __name__ == "__main__":
    build()
