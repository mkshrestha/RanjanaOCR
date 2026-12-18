"""Character and word checkpoint inference for print collection checks."""
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def reader(stage="stage1_characters"):
    import torch
    from models.crnn.runtime import load_checkpoint
    from models.crnn.data import _prepare_image
    from models.crnn.decoding import greedy_decode

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model,state = load_checkpoint(ROOT/"outputs/crnn"/stage/"best.pt",device)
    model.eval()
    cfg = state["config"]

    @torch.inference_mode()
    def predict(images):
        groups = defaultdict(list)
        out = [""]*len(images)
        for i,image in enumerate(images):
            tensor = _prepare_image(image,cfg["image_height"],cfg["max_width"],cfg["clahe"],
                                    cfg["clahe_clip_limit"],tuple(cfg["clahe_grid_size"]))
            groups[tensor.shape[-1]].append((i,tensor))
        for group in groups.values():
            for start in range(0,len(group),32):
                indices,tensors = zip(*group[start:start+32])
                texts = greedy_decode(model(torch.stack(tensors).to(device)),state["vocabulary"])
                for i,text in zip(indices,texts):
                    out[i]=text
        return out
    return predict
