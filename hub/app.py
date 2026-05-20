import os
import sys
import pickle
import io
import threading
import numpy as np
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Form, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from PIL import Image
from dotenv import load_dotenv

# ─── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
ROOT_DIR = BASE_DIR.parent

# Load env from gen-ai-medical
load_dotenv(ROOT_DIR / "gen-ai-medical" / ".env")

# ─── Global Model State ────────────────────────────────────────────────────────
models = {
    "diabetes":  None,
    "heart":     None,
    "calorie":   None,
    "pneumonia": None,
}
chatbot_available = False
rag_chain = None


# ─── Model Loader ──────────────────────────────────────────────────────────────
def load_pickle(path):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        print(f"⚠️  Could not load {path.name}: {e}")
        return None


# ─── Chatbot Init (background thread) ─────────────────────────────────────────
def _init_chatbot():
    global chatbot_available, rag_chain
    try:
        # Force sentence-transformers to use PyTorch only (avoid Keras 3 conflict)
        os.environ["USE_TORCH"] = "1"
        os.environ["USE_TF"] = "0"
        os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

        sys.path.insert(0, str(ROOT_DIR / "gen-ai-medical"))
        from src.helper import download_embedding
        from src.prompt import system_prompt
        from langchain_pinecone import PineconeVectorStore
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain.chains import create_retrieval_chain
        from langchain.chains.combine_documents import create_stuff_documents_chain
        from langchain_core.prompts import ChatPromptTemplate

        pinecone_key = os.getenv("PINECONE_API_KEY")
        gemini_key   = os.getenv("GEMINI_API_KEY")

        if pinecone_key and gemini_key:
            os.environ["PINECONE_API_KEY"] = pinecone_key
            os.environ["GOOGLE_API_KEY"]   = gemini_key
            embeddings  = download_embedding()
            docsearch   = PineconeVectorStore.from_existing_index(
                index_name="medibot", embedding=embeddings
            )
            retriever   = docsearch.as_retriever(
                search_type="similarity", search_kwargs={"k": 3}
            )
            llm         = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
            chat_prompt = ChatPromptTemplate.from_messages(
                [("system", system_prompt), ("human", "{input}")]
            )
            qa_chain    = create_stuff_documents_chain(llm, chat_prompt)
            rag_chain   = create_retrieval_chain(retriever, qa_chain)
            chatbot_available = True
            print("✅ Chatbot:         Ready")
        else:
            print("⚠️  Chatbot:         Missing API keys in .env")
    except Exception as e:
        print(f"⚠️  Chatbot:         {e}")


# ─── Lifespan (runs on startup) ────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load lightweight sklearn models synchronously
    models["diabetes"] = load_pickle(
        ROOT_DIR / "multiple disease system" / "saved model" / "trained_model.sav"
    )
    models["heart"] = load_pickle(
        ROOT_DIR / "multiple disease system" / "saved model" / "heart_trained_model.sav"
    )
    models["calorie"] = load_pickle(
        ROOT_DIR / "multiple disease system" / "calorie" / "model_pkl.sav"
    )

    print(f"✅ Diabetes model: {'Loaded' if models['diabetes'] else 'FAILED'}")
    print(f"✅ Heart model:    {'Loaded' if models['heart'] else 'FAILED'}")
    print(f"✅ Calorie model:  {'Loaded' if models['calorie'] else 'FAILED'}")

    # Load heavy TF pneumonia model in background
    def _load_pneumonia():
        models["pneumonia"] = load_pickle(ROOT_DIR / "model12 (1).pkl")
        print(f"✅ Pneumonia model:{'Loaded' if models['pneumonia'] else 'FAILED'}")
    threading.Thread(target=_load_pneumonia, daemon=True).start()

    # Load chatbot in background
    threading.Thread(target=_init_chatbot, daemon=True).start()

    yield  # Server is running


# ─── App Setup ─────────────────────────────────────────────────────────────────
app = FastAPI(title="MediAI Hub", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


# ─── Helper ────────────────────────────────────────────────────────────────────
def get_status():
    return {
        "diabetes":  models["diabetes"] is not None,
        "heart":     models["heart"] is not None,
        "pneumonia": models["pneumonia"] is not None,
        "calorie":   models["calorie"] is not None,
        "chatbot":   chatbot_available,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        "index.html", {"request": request, "models_status": get_status()}
    )


@app.get("/diabetes", response_class=HTMLResponse)
async def diabetes_page(request: Request):
    return templates.TemplateResponse("diabetes.html", {"request": request})


@app.get("/heart", response_class=HTMLResponse)
async def heart_page(request: Request):
    return templates.TemplateResponse("heart.html", {"request": request})


@app.get("/pneumonia", response_class=HTMLResponse)
async def pneumonia_page(request: Request):
    return templates.TemplateResponse(
        "pneumonia.html",
        {"request": request, "model_available": models["pneumonia"] is not None},
    )


@app.get("/calorie", response_class=HTMLResponse)
async def calorie_page(request: Request):
    return templates.TemplateResponse("calorie.html", {"request": request})


@app.get("/chatbot", response_class=HTMLResponse)
async def chatbot_page(request: Request):
    return templates.TemplateResponse(
        "chatbot.html",
        {"request": request, "chatbot_available": chatbot_available},
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  PREDICTION ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/diabetes/predict")
async def diabetes_predict(
    Pregnancies: float = Form(...),
    Glucose: float = Form(...),
    BloodPressure: float = Form(...),
    SkinThickness: float = Form(...),
    Insulin: float = Form(...),
    BMI: float = Form(...),
    DiabetesPedigreeFunction: float = Form(...),
    Age: float = Form(...),
):
    if not models["diabetes"]:
        raise HTTPException(status_code=503, detail="Diabetes model not ready yet")
    prediction = models["diabetes"].predict(
        [[Pregnancies, Glucose, BloodPressure, SkinThickness,
          Insulin, BMI, DiabetesPedigreeFunction, Age]]
    )
    is_positive = bool(prediction[0] == 1)
    return JSONResponse(
        {"result": "Diabetic" if is_positive else "Not Diabetic", "is_positive": is_positive}
    )


@app.post("/heart/predict")
async def heart_predict(
    age: float = Form(...), sex: float = Form(...), cp: float = Form(...),
    trestbps: float = Form(...), chol: float = Form(...), fbs: float = Form(...),
    restecg: float = Form(...), thalach: float = Form(...), exang: float = Form(...),
    oldpeak: float = Form(...), slope: float = Form(...), ca: float = Form(...),
    thal: float = Form(...),
):
    if not models["heart"]:
        raise HTTPException(status_code=503, detail="Heart model not ready yet")
    prediction = models["heart"].predict(
        [[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]]
    )
    is_positive = bool(prediction[0] == 1)
    return JSONResponse(
        {"result": "Heart Disease Detected" if is_positive else "No Heart Disease",
         "is_positive": is_positive}
    )


@app.post("/pneumonia/predict")
async def pneumonia_predict(file: UploadFile = File(...)):
    if not models["pneumonia"]:
        raise HTTPException(status_code=503, detail="Pneumonia model still loading, try again in 30s")
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("L")
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = img_array.reshape(1, 224, 224, 1)

    prediction = models["pneumonia"].predict(img_array)
    probability = float(prediction[0][0])  # P(NORMAL)
    is_normal = probability > 0.5
    confidence = probability * 100 if is_normal else (1 - probability) * 100
    return JSONResponse(
        {
            "result": "Normal — No Pneumonia" if is_normal else "Pneumonia Detected",
            "is_positive": not is_normal,
            "confidence": f"{confidence:.1f}",
        }
    )


@app.post("/calorie/predict")
async def calorie_predict(
    Gender: float = Form(...), Age: float = Form(...),
    Height: float = Form(...), Weight: float = Form(...),
    Duration: float = Form(...), Heart_Rate: float = Form(...),
    Body_Temp: float = Form(...),
):
    if not models["calorie"]:
        raise HTTPException(status_code=503, detail="Calorie model not ready yet")
    prediction = models["calorie"].predict(
        [[Gender, Age, Height, Weight, Duration, Heart_Rate, Body_Temp]]
    )
    return JSONResponse({"calories": round(float(prediction[0]), 1)})


@app.post("/chatbot/get")
async def chatbot_get(msg: str = Form(...)):
    if not chatbot_available or not rag_chain:
        return JSONResponse(
            {"answer": (
                "⚠️ The AI Chatbot is still loading or unavailable. "
                "Please wait a moment and try again, or check that your "
                "PINECONE_API_KEY and GEMINI_API_KEY are set in gen-ai-medical/.env"
            )}
        )
    try:
        response = rag_chain.invoke({"input": msg})
        return JSONResponse({"answer": response["answer"]})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
