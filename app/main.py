"""Silk Road Guide API.

POST /predict  multipart image -> top-3 landmarks with confidence
GET  /landmarks                -> supported landmarks with names in 4 languages
GET  /health
Run: .venv/bin/uvicorn app.main:app --port 8000
"""
import io
import json
import os

import requests
import torch
import torch.nn as nn
from pydantic import BaseModel, Field
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:  # GEMINI_API_KEY lives in .env (not committed)
    from dotenv import load_dotenv
    load_dotenv(os.path.join(ROOT, ".env"))
except ImportError:
    pass
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(ROOT, "models11"))
MAX_BYTES = 10 * 1024 * 1024
LOW_CONFIDENCE = 0.6

NAMES = {
    "registan": {"uz": "Registon", "ru": "Регистан", "en": "Registan", "ko": "레기스탄", "city": "Samarkand"},
    "shah_i_zinda": {"uz": "Shohi Zinda", "ru": "Шахи Зинда", "en": "Shah-i-Zinda", "ko": "샤히진다", "city": "Samarkand"},
    "gur_e_amir": {"uz": "Go'ri Amir", "ru": "Гур-Эмир", "en": "Gur-e-Amir", "ko": "구르 에미르", "city": "Samarkand"},
    "bibi_khanym": {"uz": "Bibixonim masjidi", "ru": "Мечеть Биби-Ханым", "en": "Bibi-Khanym Mosque", "ko": "비비하눔 모스크", "city": "Samarkand"},
    "ark_bukhara": {"uz": "Ark qal'asi", "ru": "Крепость Арк", "en": "Ark of Bukhara", "ko": "아르크 요새", "city": "Bukhara"},
    "kalyan_minaret": {"uz": "Minorai Kalon", "ru": "Минарет Калян", "en": "Kalyan Minaret", "ko": "칼론 미나레트", "city": "Bukhara"},
    "lyabi_hauz": {"uz": "Labi Hovuz", "ru": "Ляби-Хауз", "en": "Lyabi-Hauz", "ko": "랴비하우즈", "city": "Bukhara"},
    "samanid": {"uz": "Ismoil Somoniy maqbarasi", "ru": "Мавзолей Саманидов", "en": "Samanid Mausoleum", "ko": "사마니드 영묘", "city": "Bukhara"},
    "kalta_minor": {"uz": "Kalta Minor", "ru": "Кальта-Минор", "en": "Kalta Minor", "ko": "칼타 미노르", "city": "Khiva"},
    "islam_khoja": {"uz": "Islom Xo'ja minorasi", "ru": "Минарет Ислам-Ходжа", "en": "Islam Khoja Minaret", "ko": "이슬람 호자 미나레트", "city": "Khiva"},
}
OTHER = {"uz": "Tanish obida emas", "ru": "Не знакомый памятник", "en": "Not a known landmark", "ko": "알려진 명소가 아님", "city": ""}

device = "mps" if torch.backends.mps.is_available() else "cpu"
classes = json.load(open(os.path.join(MODEL_DIR, "classes.json")))
model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, len(classes))
model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "model.pt"), map_location="cpu"))
model.eval().to(device)
tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI(title="Silk Road Guide API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


SAMPLES = os.path.join(ROOT, "data", "fresh")


@app.get("/samples", include_in_schema=False)
def samples():
    return sorted(f for f in os.listdir(SAMPLES) if f.endswith(".jpg")) if os.path.isdir(SAMPLES) else []


@app.get("/samples/{name}", include_in_schema=False)
def sample(name: str):
    if name not in samples():
        raise HTTPException(404, "Not found")
    return FileResponse(os.path.join(SAMPLES, name))


@app.get("/health")
def health():
    return {"status": "ok", "device": device, "classes": len(classes)}


@app.get("/landmarks")
def landmarks():
    return [{"id": c, **NAMES[c]} for c in classes if c in NAMES]


class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=500)
    landmark: str | None = None
    lang: str = "en"


@app.post("/ask")
def ask(body: AskIn):
    from app import rag  # loaded lazily: the embedding model takes a few seconds
    if body.landmark and body.landmark not in NAMES:
        raise HTTPException(400, "Unknown landmark")
    try:
        return rag.ask(body.question, body.landmark, body.lang)
    except requests.RequestException:
        raise HTTPException(502, "Answer service is unavailable, try again")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB")
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "File is not a readable image")
    with torch.no_grad():
        probs = torch.softmax(model(tf(img).unsqueeze(0).to(device)), dim=1)[0].cpu()
    top = torch.topk(probs, 3)
    results = [{"id": classes[i], "confidence": round(p.item(), 4), **NAMES.get(classes[i], OTHER)}
               for p, i in zip(top.values, top.indices.tolist())]
    is_landmark = results[0]["id"] != "other"
    return {"top": results, "is_landmark": is_landmark,
            "confident": is_landmark and results[0]["confidence"] >= LOW_CONFIDENCE}
