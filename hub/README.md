# 🌐 MediAI Hub — Unified Web Application

The main FastAPI web application that connects all 5 medical AI modules under a single dark-mode glassmorphism interface.

## Features

- ⚡ **Single-port** — everything on `localhost:8000`
- 🔄 **Async model loading** — server starts instantly, heavy models load in background threads
- 🎨 **Modern UI** — dark mode, glassmorphism, animated tool cards, smooth transitions
- 📡 **REST API** — all predictions via clean JSON endpoints

## Setup

```bash
pip install -r requirements.txt
python app.py
# Open http://localhost:8000
```

## File Structure

```
hub/
├── app.py              # Main FastAPI application
├── requirements.txt    # Python dependencies
├── static/
│   ├── style.css       # Global dark glassmorphism design system
│   └── app.js          # Async forms, animations, chatbot logic
└── templates/
    ├── base.html        # Shared navbar + footer layout
    ├── index.html       # Landing page with 5 animated tool cards
    ├── diabetes.html    # Diabetes prediction (8 inputs)
    ├── heart.html       # Heart disease detection (13 inputs + dropdowns)
    ├── pneumonia.html   # X-ray drag & drop upload + confidence bar
    ├── calorie.html     # Calorie predictor + count-up animation
    └── chatbot.html     # AI chat with typing indicator + suggested questions
```

## Model Loading Strategy

```python
# Fast sklearn models → loaded synchronously at startup
diabetes_model = load_pickle("diabetes_model.sav")   # ~27KB, instant
heart_model    = load_pickle("heart_model.sav")       # ~1KB, instant
calorie_model  = load_pickle("calorie_model.sav")     # ~436KB, instant

# Heavy models → loaded in background threads (server stays responsive)
threading.Thread(target=load_pneumonia_model).start() # 23MB CNN
threading.Thread(target=init_chatbot_rag).start()      # Downloads embeddings
```

## Environment Variables

The hub reads `gen-ai-medical/.env` automatically for chatbot API keys:

```env
PINECONE_API_KEY=...
GEMINI_API_KEY=...
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Dashboard landing page |
| POST | `/diabetes/predict` | Diabetes prediction |
| POST | `/heart/predict` | Heart disease prediction |
| POST | `/pneumonia/predict` | Pneumonia X-ray analysis |
| POST | `/calorie/predict` | Calorie burn prediction |
| POST | `/chatbot/get` | AI chatbot response |
