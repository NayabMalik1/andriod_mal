import numpy as np
import torch

from SETTINGS import (
    ensure_folders,
    FAMILIES,
    GRAY_SUPPORT_DIR,
    SUPPORT_EMB_DIR,
    model_weight_path,
)
from MakeEmbedding import make_embedding

from Models.Exp1_CNN4 import Exp1_CNN4
from Models.Exp2_CNN6 import Exp2_CNN6
from Models.Exp3_ResNet34 import Exp3_ResNet34

from PIL import Image

def load_model(exp: str, device="cpu"):
    if exp == "exp1":
        m = Exp1_CNN4(128)
    elif exp == "exp2":
        m = Exp2_CNN6(128, dropout=0.5)
    elif exp == "exp3":
        m = Exp3_ResNet34(128)
    else:
        raise ValueError("exp must be exp1/exp2/exp3")

    w = model_weight_path(exp)
    if not w.exists():
        raise FileNotFoundError(f"Model weights not found: {w}")

    m.load_state_dict(torch.load(w, map_location=device))
    m.to(device)
    m.eval()
    return m

def save_support_embeddings(exp="exp1", device="cpu"):
    ensure_folders()
    model = load_model(exp, device=device)

    written = 0
    for fam in FAMILIES:
        src_dir = GRAY_SUPPORT_DIR / exp / fam
        out_dir = SUPPORT_EMB_DIR / exp / fam
        out_dir.mkdir(parents=True, exist_ok=True)

        for img_path in src_dir.glob("*.png"):
            img = Image.open(img_path).convert("L")
            emb = make_embedding(model, img, device=device)
            np.save(out_dir / f"{img_path.stem}.npy", emb)
            written += 1

    return {"experiment": exp, "embeddings_saved": written}

if __name__ == "__main__":
    print(save_support_embeddings("exp1"))
