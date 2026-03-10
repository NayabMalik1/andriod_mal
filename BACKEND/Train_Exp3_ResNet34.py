import json
from operator import le
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

print("[INFO] training function entered")
print("[INFO] building dataset...")
from SETTINGS import ensure_folders, TRAINED_MODELS_DIR, history_path, GRAY_DATASET_DIR
from Models.Exp3_ResNet34 import Exp3_ResNet34
from Train_Exp1_CNN4 import PairDataset, ContrastiveLoss

print("[INFO] training function entered")
print("[INFO] building dataset...")


def train_exp3(train_families, epochs=1, batch=2, lr=5e-4, device="cpu"):
    ensure_folders()
    TRAINED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] training on device: {device}")

    # family image count check
    for fam in train_families:
        fam_dir = GRAY_DATASET_DIR / "exp3" / fam
        files = list(fam_dir.glob("*.png"))
        print(f"[INFO] {fam}: {len(files)} images found in {fam_dir}")

    ds = PairDataset(GRAY_DATASET_DIR, "exp3", train_families, pairs_per_epoch=100)
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=0)

    print(f"[INFO] dataset built with {len(ds)} pairs")
    print(f"[INFO] dataloader built with {len(dl)} batches")

    model = Exp3_ResNet34(out_dim=128).to(device)
    loss_fn = ContrastiveLoss(margin=1.0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"[INFO] model, loss function, and optimizer initialized")

    history = {
        "experiment": "exp3",
        "epochs": [],
        "train_families": train_families,
        "batch_size": batch,
        "lr": lr,
    }

    best_loss = float("inf")

    print(f"[INFO] starting training for {epochs} epochs...")

    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0

        for i, (x1, x2, y) in enumerate(tqdm(dl, desc=f"Exp3 Epoch {ep}/{epochs}")):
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
        print(f"Exp3 Epoch {ep}: loss={avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), TRAINED_MODELS_DIR / "exp3_resnet34.pt")

    history["best_loss"] = round(best_loss, 6)
    history_path("exp3").write_text(json.dumps(history, indent=2))

    return history


if __name__ == "__main__":
    print(train_exp3(["Adware", "Banking", "Riskware"], epochs=1, batch=2, device="cpu"))