"""Build a code-only sibling launcher for the existing Acer photo dataset."""
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
START = """from pathlib import Path
import sys

if __name__ == "__main__":
    import torch
    from models.trocr import train
    code = Path(__file__).resolve().parent
    root = code.parent / "PhotoCRNN_B"
    base = root / "outputs/photographed"
    mode = sys.argv[1:]
    if mode not in ([], ["--resume"], ["--check"]):
        raise SystemExit("Use start.py [--resume | --check]")
    sys.argv = ["train", "--project-root", str(root), "--config", str(code / "configs/trocr_optimized.json"),
                "--stage", "characters", "--dataset", "photographed", "--epochs", "50",
                "--output-dir", "outputs/photographed/trocr/stage1_characters", "--recovery-steps", "500"]
    if mode == ["--resume"]:
        sys.argv.extend(["--resume-from-checkpoint", "auto"])
    cfg = train.parse_args()
    print(cfg.pretrained, cfg.dataset, cfg.epochs, cfg.batch_size, cfg.gradient_accumulation_steps,
          cfg.eval_batch_size, cfg.dynamic_padding, cfg.extend_iast_vocab, cfg.output_dir)
    if mode == ["--check"]:
        raise SystemExit(0)
    shared = base / "characters/character_split.csv"
    crnn = base / "crnn/stage1_characters/split.csv"
    if not shared.exists() or not crnn.exists() or shared.read_bytes() != crnn.read_bytes():
        raise SystemExit("Missing or different CRNN split. Keep PhotoCRNN_B beside PhotoTrOCR_B.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Use the Acer CRNN environment.")
    print(torch.cuda.get_device_name(0))
    train.main()
"""

if __name__ == "__main__":
    dest = ROOT / "outputs/transfers/Acer_TrOCR_B_50.zip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("start.py", START)
        for name in ["configs/trocr_optimized.json", "models/__init__.py", "models/photo_data.py",
                     "evaluation/__init__.py", "evaluation/metrics.py", "models/trocr/requirements-trocr.txt"]:
            z.write(ROOT / name, name)
        for folder in ["models/crnn", "models/trocr", "utils"]:
            for path in sorted((ROOT / folder).glob("*.py")):
                z.write(path, path.relative_to(ROOT))
    print(dest, dest.stat().st_size)
