import json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from SETTINGS import ensure_folders, TRAINED_MODELS_DIR, history_path, GRAY_DATASET_DIR
from Models.Exp2_CNN6 import Exp2_CNN6
from Train_Exp1_CNN4 import PairDataset, ContrastiveLoss

def train_exp2(train_families, epochs=1, batch=4, lr=1e-3, device="cpu"):
    ensure_folders()
    TRAINED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if device == "cpu":
        torch.set_num_threads(2)

    print(f"[INFO] training on device: {device}")

    for fam in train_families:
        fam_dir = GRAY_DATASET_DIR / "exp2" / fam
        files = list(fam_dir.glob("*.png"))
        print(f"[INFO] {fam}: {len(files)} images found in {fam_dir}")

    ds = PairDataset(GRAY_DATASET_DIR, "exp2", train_families, pairs_per_epoch=100)
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=0)

    print(f"[INFO] dataset built with {len(ds)} pairs")
    print(f"[INFO] dataloader built with {len(dl)} batches")

    model = Exp2_CNN6(out_dim=128, dropout=0.5).to(device)
    loss_fn = ContrastiveLoss(margin=1.0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    print("[INFO] model, loss function, and optimizer initialized")

    history = {
        "experiment": "exp2",
        "epochs": [],
        "train_families": train_families,
        "batch_size": batch,
        "lr": lr,
    }

    best_loss = float("inf")

    print(f"[INFO] starting training for {epochs} epochs...")

    for ep in range(1, epochs + 1):
        print(f"[INFO] epoch {ep} started")
        model.train()
        total = 0.0

        for i, (x1, x2, y) in enumerate(tqdm(dl, desc=f"Exp2 Epoch {ep}/{epochs}")):
            if i == 0:
                print(f"[INFO] first batch received: x1={x1.shape}, x2={x2.shape}, y={y.shape}")

            x1, x2, y = x1.to(device), x2.to(device), y.to(device)
            e1, e2 = model(x1), model(x2)
            loss = loss_fn(e1, e2, y)

            opt.zero_grad()
            loss.backward()
            opt.step()

            total += float(loss.item())

        avg_loss = total / len(dl)
        history["epochs"].append({"epoch": ep, "loss": round(avg_loss, 6)})
        print(f"Exp2 Epoch {ep}: loss={avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), TRAINED_MODELS_DIR / "exp2_cnn6.pt")
            print("[INFO] best model saved")

    history["best_loss"] = round(best_loss, 6)
    history_path("exp2").write_text(json.dumps(history, indent=2))
    print("[INFO] history saved")

    return history

if __name__ == "__main__":
    print(train_exp2(["Adware", "Banking", "Riskware"], epochs=1, batch=4, device="cpu"))