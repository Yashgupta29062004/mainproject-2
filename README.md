# 🏥 MediAI Hub — Unified Medical AI Platform

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green?logo=fastapi)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-orange?logo=tensorflow)
![LangChain](https://img.shields.io/badge/LangChain-0.3-teal)
![Gemini](https://img.shields.io/badge/Gemini-2.5%20Flash-blue?logo=google)
![Pinecone](https://img.shields.io/badge/Pinecone-VectorDB-purple)
![License](https://img.shields.io/badge/License-MIT-yellow)

**A single, beautiful web platform connecting 5 medical AI tools — disease prediction, deep learning diagnostics, and a RAG-powered AI chatbot.**

[Live Demo](#) · [Report Bug](issues) · [Request Feature](issues)

</div>

---

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Quick Start](#quick-start)
- [Modules](#modules)
- [API Reference](#api-reference)
- [Environment Variables](#environment-variables)
- [Contributing](#contributing)

---

## 🎯 Overview

MediAI Hub is a unified medical AI platform that brings together **5 independent AI/ML systems** under one beautiful dark-mode web interface. Built with FastAPI, it serves predictions from classical machine learning models, a CNN deep learning model, and a production-grade Retrieval-Augmented Generation (RAG) chatbot — all on a single port.

---

## ✨ Features

| Tool | Description | Tech |
|------|-------------|------|
| 🩸 **Diabetes Prediction** | 8-parameter clinical risk assessment | scikit-learn |
| ❤️ **Heart Disease Detection** | 13-feature coronary artery disease prediction | scikit-learn |
| 🫁 **Pneumonia Detection** | CNN diagnosis from chest X-ray images | TensorFlow / Keras |
| 🔥 **Calorie Burn Predictor** | Exercise calorie estimation from biometrics | XGBoost |
| 🤖 **Gen AI Medical Chatbot** | RAG-powered chatbot over medical literature | LangChain + Gemini + Pinecone |

---

## 📁 Project Structure

```
mediai-hub/
├── 📁 hub/                        # Main unified FastAPI application
│   ├── app.py                     # Core backend — loads all models & routes
│   ├── requirements.txt           # Hub dependencies
│   ├── static/
│   │   ├── style.css              # Dark glassmorphism design system
│   │   └── app.js                 # Async fetch forms + animations
│   └── templates/
│       ├── base.html              # Shared navbar + footer
│       ├── index.html             # Landing dashboard
│       ├── diabetes.html          # Diabetes prediction form
│       ├── heart.html             # Heart disease form
│       ├── pneumonia.html         # X-ray upload + CNN result
│       ├── calorie.html           # Calorie predictor
│       └── chatbot.html           # AI chat interface
│
├── 📁 disease-prediction/         # Standalone disease prediction module
│   ├── README.md
│   ├── diabetes_heart_app.py      # Original Streamlit app
│   └── saved-models/
│       ├── diabetes_model.sav     # Trained sklearn model (~27KB)
│       └── heart_model.sav        # Trained SVC model (~1KB)
│
├── 📁 calorie-prediction/         # Calorie burn prediction API
│   ├── README.md
│   ├── calorie_api.py             # FastAPI calorie endpoint
│   └── calorie_model.sav          # Trained XGBoost model (~436KB)
│
├── 📁 pneumonia-detection/        # CNN X-ray classification module
│   ├── README.md
│   └── pneumonia_training.py      # Model training notebook (from Colab)
│                                  # ⚠️ pneumonia_model.pkl NOT committed (23MB)
│                                  #    Download from releases or train locally
│
├── 📁 gen-ai-chatbot/             # RAG Medical Chatbot
│   ├── README.md
│   ├── app.py                     # Standalone FastAPI chatbot server
│   ├── requirements.txt
│   ├── setup.py
│   ├── Dockerfile
│   ├── .env.example               # ← Copy to .env and fill your keys
│   └── src/
│       ├── helper.py              # Embeddings + PDF loader
│       ├── prompt.py              # System prompt
│       └── store_index.py         # Pinecone ingestion script
│
├── .gitignore
├── README.md                      # ← You are here
└── LICENSE
```

---

## 🛠️ Tech Stack

**Backend**
- [FastAPI](https://fastapi.tiangolo.com/) — async REST API framework
- [Uvicorn](https://www.uvicorn.org/) — ASGI server
- [scikit-learn](https://scikit-learn.org/) — diabetes & heart disease models
- [TensorFlow 2.18](https://tensorflow.org/) — pneumonia CNN model
- [XGBoost](https://xgboost.readthedocs.io/) — calorie prediction model

**Gen AI & RAG**
- [LangChain](https://langchain.com/) — RAG orchestration
- [Google Gemini 2.5 Flash](https://deepmind.google/technologies/gemini/) — LLM
- [Pinecone](https://pinecone.io/) — vector database for medical embeddings
- [sentence-transformers](https://sbert.net/) — `all-MiniLM-L6-v2` embeddings

**Frontend**
- Vanilla HTML + CSS + JavaScript
- Dark-mode glassmorphism design
- Jinja2 templating

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Pinecone account + API key
- Google Gemini API key

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/mediai-hub.git
cd mediai-hub
```

### 2. Install dependencies
```bash
pip install -r hub/requirements.txt
```

### 3. Set up environment variables
```bash
cp gen-ai-chatbot/.env.example gen-ai-chatbot/.env
# Edit .env and add your PINECONE_API_KEY and GEMINI_API_KEY
```

### 4. Add the pneumonia model
The pneumonia model (`pneumonia_model.pkl`) is too large for GitHub (23MB).  
**Option A:** Download from the [Releases](releases) page and place it in the project root.  
**Option B:** Train it yourself using `pneumonia-detection/pneumonia_training.py` on the [Kaggle Chest X-Ray dataset](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia).

### 5. Run the hub
```bash
cd hub
python app.py
```

Open **http://localhost:8000** in your browser. 🎉

---

## 📦 Modules

### 🩸 Diabetes Prediction
- **Dataset:** PIMA Indians Diabetes Dataset
- **Algorithm:** Logistic Regression (scikit-learn)
- **Inputs:** Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DPF, Age
- **Output:** Diabetic / Not Diabetic

### ❤️ Heart Disease Detection
- **Dataset:** Cleveland Heart Disease Dataset (UCI)
- **Algorithm:** Support Vector Classifier (SVC)
- **Inputs:** 13 clinical features (age, sex, chest pain type, etc.)
- **Output:** Heart Disease Detected / No Heart Disease

### 🫁 Pneumonia Detection
- **Dataset:** [Kaggle Chest X-Ray Images](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)
- **Architecture:** 7-layer CNN (Conv2D + BatchNorm + MaxPooling)
- **Techniques:** Data augmentation, class imbalance handling
- **Input:** Chest X-ray image (224×224 grayscale)
- **Output:** Pneumonia / Normal + Confidence score

### 🔥 Calorie Burn Predictor
- **Algorithm:** XGBoost Regressor
- **Inputs:** Gender, Age, Height, Weight, Duration, Heart Rate, Body Temperature
- **Output:** Estimated calories burned (kcal)

### 🤖 Gen AI Medical Chatbot
- **Architecture:** RAG (Retrieval-Augmented Generation)
- **Knowledge Base:** Medical literature PDFs → chunked → embedded → stored in Pinecone
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
- **LLM:** Google Gemini 2.5 Flash
- **Framework:** LangChain

---

## 🔌 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Landing dashboard |
| `GET` | `/diabetes` | Diabetes prediction page |
| `POST` | `/diabetes/predict` | Run diabetes prediction |
| `GET` | `/heart` | Heart disease page |
| `POST` | `/heart/predict` | Run heart disease prediction |
| `GET` | `/pneumonia` | Pneumonia detection page |
| `POST` | `/pneumonia/predict` | Analyse X-ray image |
| `GET` | `/calorie` | Calorie predictor page |
| `POST` | `/calorie/predict` | Predict calories burned |
| `GET` | `/chatbot` | AI chatbot page |
| `POST` | `/chatbot/get` | Send a chat message |

---

## 🔑 Environment Variables

Create `gen-ai-chatbot/.env` with:

```env
PINECONE_API_KEY=your_pinecone_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
```

Get your keys from:
- Pinecone: https://app.pinecone.io/
- Gemini: https://aistudio.google.com/app/apikey

> ⚠️ **Never commit your `.env` file.** It is already listed in `.gitignore`.

---

## 🤝 Contributing

1. Fork the project
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more information.

---

## 👨‍💻 Author

**Yash Gupta**  
Built as part of a medical AI portfolio project combining classical ML, deep learning, and generative AI.

---

<div align="center">
Made with ❤️ | FastAPI + TensorFlow + LangChain + Gemini
</div>
