from fastapi import FastAPI
import os
import joblib
import gdown

app = FastAPI()

FILE_ID = "1Pw4vR5Tv5VkfSsi0Ke6QhUohTG5alqNG"
MODEL_PATH = "model.pkl"

def download_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading model from Google Drive...")
        url = f"https://drive.google.com/uc?id={FILE_ID}"
        gdown.download(url, MODEL_PATH, quiet=False)
        print("Model downloaded successfully!")

download_model()

print("Loading model...")
model = joblib.load(MODEL_PATH)
print("Model loaded successfully!")

@app.get("/")
def home():
    return {"status": "Model API Running Successfully"}

@app.post("/predict")
def predict(data: dict):
    """
    Example Input:
    {
      "features": [1, 2, 3, 4]
    }
    """
    features = data.get("features")

    if features is None:
        return {"error": "Missing 'features' in request body"}

    prediction = model.predict([features])

    return {"prediction": prediction.tolist()}
