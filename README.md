# Silk Road Guide

Photograph a historic site in Uzbekistan, and the app tells you what it is and answers your questions about it in Uzbek, Russian, English or Korean.

1. **Recognition.** A MobileNetV2 model fine-tuned on photos I collected and cleaned recognises 10 landmarks in Samarkand, Bukhara and Khiva, or says the photo shows none of them.
2. **RAG guide.** Questions are answered by Gemini using only passages retrieved from a small knowledge base (multilingual e5 embeddings + Qdrant), with [n] citations. When the answer is not in the passages, it says so instead of guessing.

| | |
|---|---|
| Landmarks | Registan, Shah-i-Zinda, Gur-e-Amir, Bibi-Khanym (Samarkand) · Ark, Kalyan minaret, Lyabi-Hauz, Samanid mausoleum (Bukhara) · Kalta Minor, Islam Khoja minaret (Khiva) |
| Classifier | MobileNetV2 (ImageNet weights) + 11-class head (10 landmarks + `other`), **97.1 % validation accuracy**, 19 / 20 on unseen photos |
| RAG | 46 chunks from 10 knowledge files (Wikipedia, UNESCO) → `intfloat/multilingual-e5-small` → Qdrant (cosine) → Gemini with model fallback |
| API | FastAPI: `POST /predict`, `POST /ask`, `GET /landmarks`, `GET /health`, plus a demo page at `/` |

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env        # add a Gemini API key (https://aistudio.google.com/apikey)
.venv/bin/uvicorn app.main:app --port 8000
```

Open http://localhost:8000, upload a photo and ask a question. Without a key, `/ask` returns the retrieved passages only.

```bash
curl -F "file=@photo.jpg" localhost:8000/predict
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Registon qachon qurilgan?", "landmark": "registan", "lang": "uz"}'
```

The trained model (`models11/`, 9 MB) is in the repository. The photos are not: they come from web image search, so `scripts/` holds the code to collect them again.

## How it was built

### 1. Dataset
`scripts/scrape.py` downloads photos with DuckDuckGo image search (3–4 queries per landmark), skips images smaller than 200 px and removes duplicates with a perceptual hash. I reviewed every class on numbered contact sheets (`scripts/contact_sheet.py`) and removed 77 images: interiors, tile close-ups and wrong buildings. Result: **857 landmark photos**.

### 2. Classifier
`scripts/train.py`: MobileNetV2 with ImageNet weights, 3 epochs training only the new head, then full fine-tuning at a lower learning rate; augmentation with random crops, flips and colour jitter; stratified 80/20 split; trained on an Apple M1 Pro GPU (MPS). The first 10-class model reached 96.4 %. Its mistakes were between blue-dome Timurid buildings (Bibi-Khanym vs Gur-e-Amir).

### 3. Open-set fix: the `other` class
A test photo of a Christmas tree in a hotel lobby came back as Lyabi-Hauz with 98 % confidence, because a closed-set classifier always picks one of its classes. I added an 11th class with 362 photos (`scripts/scrape_other.py`): everyday scenes (lobbies, food, people, streets, mountains, bazaars) and look-alike buildings that are not in the set (Blue Mosque, Taj Mahal, Shah Mosque, Hazrati Imam and others).

| | 10 classes | 11 classes |
|---|---|---|
| Validation accuracy | 96.4 % (167 images) | **97.1 %** (239 images) |
| Unseen landmark photos | 19 / 20 | 19 / 20 |
| Christmas tree photo | Lyabi-Hauz 98 % | **other 97 %** |
| Tourists / mountains / bazaar | wrong landmark | **other 98.6–99.9 %** |

The unseen test set is 20 photos found with different queries and checked by hash to be absent from the training data. The miss is a close-up of the Bibi-Khanym dome. Caveat: all photos come from the web, so real phone photos may score lower.

A second check on 8 openly licensed (CC0) photos from Wikimedia Commons, including Registan at night: **8 / 8 correct**, 94.6–99.8 % confidence. These photos are the samples on the demo page (`app/static/img/`).

### 4. Knowledge base
`knowledge/*.md`: one file per landmark, ~1,840 words in total, split into sections (Overview, History, Architecture, UNESCO status, Visiting tips), sources in the front matter. Prices and opening hours are left out on purpose because they change; the guide sends visitors to the ticket office instead.

### 5. RAG (`app/rag.py`)
- One chunk per section, with the landmark name and city prepended so short sections still match.
- e5 needs `passage:` / `query:` prefixes; a multilingual model lets questions in four languages match English text.
- When a photo is recognised, retrieval is filtered to that landmark.
- The prompt allows only the numbered passages, asks for citations and an answer in the visitor's language.
- Gemini models are tried in order (`gemini-flash-latest` → `gemini-3.5-flash-lite` → `gemini-flash-lite-latest`) on 429, 503 or timeout. During testing the main model returned 503 "high demand", and the fallback answered.

Checks:

| Question | Answer |
|---|---|
| UZ "Registon qachon qurilgan?" | The three madrasas with their dates [2] |
| RU "Кто похоронен в Гур-Эмире?" | Timur, Muhammad Sultan, Shah Rukh, Ulugh Beg [1, 2] |
| KO "칼타 미노르는 왜 완성되지 않았나요?" | Work stopped after the khan's death in 1855 [1] |
| EN "Why did Genghis Khan spare it?" (Kalyan) | The legend [1] |
| "How much is a ticket?" | Prices change, ask at the ticket office |
| "Who is the president of France?" | I do not have that information |

## Demo page

`app/static/index.html`: a single page in the colours of Samarkand tilework (lapis, turquoise, gold) with a girih pattern, available in 4 languages. Pick a sample photo or upload your own, see the prediction with confidence, then ask the guide; answers show [n] citations and an expandable source list. Sample photos: Wikimedia Commons, CC0 (author Bgag and Lasterna).

## Live camera

![Live camera: a photo of Registan on a phone screen, recognised through the laptop webcam](docs/live_camera.jpg)

The same idea as a webcam face-detection demo, applied to landmarks: the page opens the camera, sends a downscaled frame to `/predict` about every 0.7 s (the next frame waits until the previous answer arrives) and shows the result over the video. The frame turns green on a confident match and says it is still looking when the model answers `other`. "This one" freezes the frame and opens the guide chat for that landmark.

The model is a classifier, not a detector: it says *which* landmark is in the frame, not *where*, so there is no bounding box. One frame takes about 30 ms on an M1 Pro (MPS). Browsers allow the camera only on `https://` or `localhost`, so testing from a phone needs HTTPS (for example after deployment).

Real webcam test (screenshot above): a photo of Registan shown on a phone screen → **Registan 83.3 %**, 42 ms per frame. With a simulated camera stream: the Registan photo → 99.7 %, an empty scene → "looking for a landmark", and the capture button stays disabled until a landmark is seen.

## Project layout

```
app/main.py        FastAPI: model loading, /predict, /ask, demo page
app/rag.py         chunking, embeddings, Qdrant, Gemini
app/static/        demo page (4 languages) and CC0 sample photos
knowledge/         landmark texts used by RAG
models11/          trained classifier (model.pt, classes.json, metrics.json)
scripts/           scraping, review sheets, training
```

## Next
A Next.js front end and a deployment with Docker on Google Cloud.
