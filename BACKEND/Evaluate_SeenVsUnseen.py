import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from SETTINGS import (
    ensure_folders,
    FAMILIES,
    TRAIN_FAMILIES_DEFAULT,
    GRAY_DATASET_DIR,
    SUPPORT_EMB_DIR,
    DEFAULT_THRESHOLD,
    model_weight_path,
    evaluation_path,
)
from MakeEmbedding import make_embedding
from CompareSupport import euclidean, abs_distance
from DecideResult import decide

from Models.Exp1_CNN4 import Exp1_CNN4
from Models.Exp2_CNN6 import Exp2_CNN6
from Models.Exp3_ResNet34 import Exp3_ResNet34

DEVICE = "cpu"

def load_model(exp: str):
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
        raise FileNotFoundError(f"Trained weights not found: {w}")

    m.load_state_dict(torch.load(w, map_location=DEVICE))
    m.to(DEVICE)
    m.eval()
    return m

def load_support_embeddings(exp: str):
    support = []
    base = SUPPORT_EMB_DIR / exp
    if not base.exists():
        raise FileNotFoundError(f"Support embeddings folder missing: {base}")

    for fam in FAMILIES:
        fam_dir = base / fam
        for p in fam_dir.glob("*.npy"):
            support.append((fam, p.stem, np.load(p)))

    if not support:
        raise RuntimeError(f"No support embeddings found in {base}")
    return support

def support_stems_by_family(exp: str):
    stems = defaultdict(set)
    base = SUPPORT_EMB_DIR / exp
    for fam in FAMILIES:
        fam_dir = base / fam
        for p in fam_dir.glob("*.npy"):
            stems[fam].add(p.stem)
    return stems

def predict_one_image(exp: str, model, img_path: Path, support, threshold: float):
    img = Image.open(img_path).convert("L")
    q = make_embedding(model, img, device=DEVICE)

    best = None
    for fam, sample_stem, emb in support:
        d = euclidean(q, emb) if exp == "exp1" else abs_distance(q, emb)
        if best is None or d < best["score"]:
            best = {"family": fam, "matched_sample": sample_stem, "score": float(d)}

    decision = decide(best["family"], best["score"], threshold)
    return decision["family"], best["score"], best["matched_sample"]

def pct(a, b):
    return 0.0 if b == 0 else round((a / b) * 100.0, 2)

def evaluate(exp: str = "exp1", threshold: float | None = None, train_families=None):
    ensure_folders()

    threshold = DEFAULT_THRESHOLD[exp] if threshold is None else float(threshold)
    train_families = train_families or TRAIN_FAMILIES_DEFAULT
    seen_set = set(train_families)
    unseen_fams = [f for f in FAMILIES if f not in seen_set]

    model = load_model(exp)
    support = load_support_embeddings(exp)
    support_stems = support_stems_by_family(exp)

    total = 0
    correct = 0
    seen_total = 0
    seen_correct = 0
    unseen_total = 0
    unseen_correct = 0

    per_family = defaultdict(lambda: {"total": 0, "correct": 0})
    confusion = defaultdict(lambda: defaultdict(int))
    predictions = []

    for true_fam in FAMILIES:
        img_dir = GRAY_DATASET_DIR / exp / true_fam
        if not img_dir.exists():
            continue

        for img_path in img_dir.glob("*.png"):
            if img_path.stem in support_stems[true_fam]:
                continue

            pred_fam, score, matched = predict_one_image(exp, model, img_path, support, threshold)

            predictions.append({
                "file": img_path.name,
                "true_family": true_fam,
                "pred_family": pred_fam,
                "score": score,
                "matched_support": matched,
            })

            total += 1
            per_family[true_fam]["total"] += 1
            confusion[true_fam][pred_fam] += 1

            if pred_fam == true_fam:
                correct += 1
                per_family[true_fam]["correct"] += 1

            if true_fam in seen_set:
                seen_total += 1
                if pred_fam == true_fam:
                    seen_correct += 1
            else:
                unseen_total += 1
                if pred_fam == true_fam:
                    unseen_correct += 1

    per_family_results = {}
    precision_sum = 0.0
    recall_sum = 0.0
    f1_sum = 0.0
    class_count = 0

    for fam in FAMILIES:
        tp = confusion[fam].get(fam, 0)
        fp = sum(confusion[other].get(fam, 0) for other in FAMILIES if other != fam)
        fn = sum(v for k, v in confusion[fam].items() if k != fam)

        precision = 0.0 if (tp + fp) == 0 else round(tp / (tp + fp) * 100.0, 2)
        recall = 0.0 if (tp + fn) == 0 else round(tp / (tp + fn) * 100.0, 2)

        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = round((2 * precision * recall) / (precision + recall), 2)

        t = per_family[fam]["total"]
        c = per_family[fam]["correct"]

        per_family_results[fam] = {
            "correct": c,
            "total": t,
            "accuracy": pct(c, t),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

        precision_sum += precision
        recall_sum += recall
        f1_sum += f1
        class_count += 1

    confusion_results = {}
    for true_fam in FAMILIES:
        confusion_results[true_fam] = {pred: confusion[true_fam].get(pred, 0) for pred in FAMILIES}

    results = {
        "experiment": exp,
        "threshold": threshold,
        "seen_families": list(train_families),
        "unseen_families": unseen_fams,
        "overall_accuracy": pct(correct, total),
        "seen_accuracy": pct(seen_correct, seen_total),
        "unseen_accuracy": pct(unseen_correct, unseen_total),
        "macro_precision": round(precision_sum / class_count, 2) if class_count else 0.0,
        "macro_recall": round(recall_sum / class_count, 2) if class_count else 0.0,
        "macro_f1": round(f1_sum / class_count, 2) if class_count else 0.0,
        "counts": {
            "correct": correct,
            "total": total,
            "seen_correct": seen_correct,
            "seen_total": seen_total,
            "unseen_correct": unseen_correct,
            "unseen_total": unseen_total,
        },
        "per_family": per_family_results,
        "confusion": confusion_results,
        "sample_predictions": predictions[:50],
    }

    out = evaluation_path(exp)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))

    return results

if __name__ == "__main__":
    print(evaluate("exp1"))
