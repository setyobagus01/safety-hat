from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import uvicorn
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image
import io
from scripts.preprocessing import SafetyHatDataProcessor
# Load model
tf.config.experimental_run_functions_eagerly(False)
MODEL_PATH = "models/safety_hat_model.keras"
# Try to get basic info about the model
model = tf.keras.models.load_model(MODEL_PATH)


# Class labels (adjust based on your dataset)
CLASS_NAMES = ["Hardhat",'NO-Hardhat']

app = FastAPI(title="Safety Hat Detector API")

# Initialize processor
preprocessor = SafetyHatDataProcessor()
print("test")
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        
        
        # Read file bytes
        image_bytes = await file.read()
        
        img = preprocessor.preprocess_image(image_bytes)
        print("Input shape:", img.shape)
        preds = model.predict(img)[0]
        class_id = int(np.argmax(preds))
        confidence = float(np.max(preds))
        
        return JSONResponse({
            "label": CLASS_NAMES[class_id],
            "confidence": confidence
        })
    
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)