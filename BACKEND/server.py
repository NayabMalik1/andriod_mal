from contextlib import asynccontextmanager
import json

import torch
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from SETTINGS import (
    ensure_folders,
    TRAINED_MODELS_DIR,
    DEFAULT_THRESHOLD,
    TRAIN_FAMILIES_DEFAULT,
    history_path,
    evaluation_path,
)
from ScanUserApk import scan_apk
from Evaluate_SeenVsUnseen import evaluate
from SaveSupportEmbeddings import save_support_embeddings
from DataPrep import convert_apk_folder, convert_user_apk_for_experiment

from Models.Exp1_CNN4 import Exp1_CNN4
from Models.Exp2_CNN6 import Exp2_CNN6
from Models.Exp3_ResNet34 import Exp3_ResNet34

from Train_Exp1_CNN4 import train_exp1
from Train_Exp2_CNN6 import train_exp2
from Train_Exp3_ResNet34 import train_exp3

DEVICE = "cpu"

@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_folders()
    print("Server starting up...")
    yield
    print("Server shutting down...")

app = FastAPI(title="Android Malware Detection", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def load_model(exp: str):
    if exp == "exp1":
        m = Exp1_CNN4(128)
        w = TRAINED_MODELS_DIR / "exp1_cnn4.pt"
    elif exp == "exp2":
        m = Exp2_CNN6(128, dropout=0.5)
        w = TRAINED_MODELS_DIR / "exp2_cnn6.pt"
    elif exp == "exp3":
        m = Exp3_ResNet34(128)
        w = TRAINED_MODELS_DIR / "exp3_resnet34.pt"
    else:
        raise ValueError("experiment must be exp1/exp2/exp3")

    if not w.exists():
        raise FileNotFoundError(f"Model file not found: {w}")

    m.load_state_dict(torch.load(w, map_location=DEVICE))
    m.to(DEVICE)
    m.eval()
    return m

@app.get("/")
def home():
    return {"message": "Malware Detection API Running"}

@app.get("/health")
def health():
    return {"ok": True, "device": DEVICE}

@app.get("/experiments")
def experiments():
    return {
        "experiments": [
            {"id": "exp1", "name": "CNN4", "default_threshold": DEFAULT_THRESHOLD["exp1"]},
            {"id": "exp2", "name": "CNN6 + Dropout", "default_threshold": DEFAULT_THRESHOLD["exp2"]},
            {"id": "exp3", "name": "ResNet34", "default_threshold": DEFAULT_THRESHOLD["exp3"]},
        ],
        "default_train_families": TRAIN_FAMILIES_DEFAULT,
    }

@app.post("/convert/dataset")
def convert_dataset():
    try:
        return convert_apk_folder("dataset")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/convert/support")
def convert_support():
    try:
        return convert_apk_folder("support")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train")
def train(
    experiment: str = Form(...),
    epochs: int = Form(8),
    batch: int = Form(32),
    lr: float = Form(1e-3),
    train_families: str = Form("Adware,Banking,Riskware"),
):
    try:
        families = [x.strip() for x in train_families.split(",") if x.strip()]

        if experiment == "exp1":
            history = train_exp1(families, epochs=epochs, batch=batch, lr=lr, device=DEVICE)
        elif experiment == "exp2":
            history = train_exp2(families, epochs=epochs, batch=batch, lr=lr, device=DEVICE)
        elif experiment == "exp3":
            history = train_exp3(families, epochs=epochs, batch=batch, lr=lr, device=DEVICE)
        else:
            raise ValueError("Invalid experiment")

        return {"status": "trained", "history": history}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/support/generate")
def generate_support(experiment: str = Form(...)):
    try:
        return save_support_embeddings(experiment, device=DEVICE)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/evaluate")
def run_evaluate(
    experiment: str = Form(...),
    threshold: float | None = Form(None),
    train_families: str = Form("Adware,Banking,Riskware"),
):
    try:
        families = [x.strip() for x in train_families.split(",") if x.strip()]
        result = evaluate(experiment, threshold=threshold, train_families=families)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/performance")
def performance():
    try:
        out = {}
        for exp in ["exp1", "exp2", "exp3"]:
            p = evaluation_path(exp)
            h = history_path(exp)

            out[exp] = {
                "evaluation": json.loads(p.read_text()) if p.exists() else None,
                "history": json.loads(h.read_text()) if h.exists() else None,
            }
        return out
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/scan")
async def scan(
    apk: UploadFile = File(...),
    experiment: str = Form("exp1"),
    threshold: float | None = Form(None),
):
    try:
        apk_bytes = await apk.read()
        model = load_model(experiment)
        user_img_info = convert_user_apk_for_experiment(apk_bytes, experiment, file_stem=apk.filename.rsplit(".", 1)[0])
        result = scan_apk(apk_bytes, experiment, model, threshold=threshold, device=DEVICE)
        result["user_image"] = user_img_info
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": exc.errors(), "body": str(exc.body)})
