from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import nibabel as nib
import uvicorn
from pydantic import BaseModel
from typing import Dict, Any
import os
import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model

# Import our custom modules
from utils.data_processor import DataProcessor
from config import Config

app = FastAPI(
    title="Lung Nodule AI Assistant API",
    description="FastAPI backend for lung nodule classification",
    version="1.0.0"
)

# Add CORS middleware for Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your Streamlit app URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and preprocessing params
model = None
preprocessing_params = None

class PredictionResponse(BaseModel):
    classification: str
    confidence: float
    probability_malignant: float
    probability_benign: float
    features: Dict[str, Any]

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str

@app.on_event("startup")
async def startup_event():
    """Load the model and preprocessing parameters on startup"""
    global model, preprocessing_params

    try:
        # Load the trained model
        model_path = Config.MODEL_PATH
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        model = load_model(model_path)
        print(f"✓ Loaded model from {model_path}")

        # Load preprocessing parameters
        params_path = os.path.join(os.path.dirname(model_path), 'preprocessing_params.pkl')
        if os.path.exists(params_path):
            with open(params_path, 'rb') as f:
                preprocessing_params = pickle.load(f)
            print(f"✓ Loaded preprocessing parameters")
        else:
            # Use defaults if pickle file not found
            preprocessing_params = {
                'patch_size': 64,
                'min_bound': -1000.0,
                'max_bound': 400.0,
                'input_shape': (64, 64, 64, 1)
            }
            print("⚠️ Using default preprocessing parameters")

    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        print("⚠️ Predictions are disabled until a model is available")
        model = None
        preprocessing_params = {
            'patch_size': 64,
            'min_bound': -1000.0,
            'max_bound': 400.0,
            'input_shape': (64, 64, 64, 1)
        }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health and model status"""
    return HealthResponse(
        status="model not available" if model is None else "healthy",
        model_loaded=model is not None,
        model_path=Config.MODEL_PATH
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict_nodule(file: UploadFile = File(...)):
    """
    Predict nodule classification from uploaded NIfTI file

    Args:
        file: NIfTI file (.nii or .nii.gz)

    Returns:
        Prediction results with classification and confidence
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not available. No prediction was made."
        )

    try:
        # Validate file
        is_valid, message = DataProcessor.validate_file(file)
        if not is_valid:
            raise HTTPException(status_code=400, detail=message)

        # Process the uploaded file
        file_content = await file.read()
        temp_path = f"/tmp/{file.filename}"

        # Save uploaded file temporarily
        with open(temp_path, "wb") as f:
            f.write(file_content)

        try:
            # Preprocess the NIfTI file
            patch, error = DataProcessor.preprocess_image(temp_path)
            if error:
                raise HTTPException(status_code=400, detail=error)

            pred_proba = model.predict(patch, verbose=0)[0][0]

            # Apply threshold
            pred_class = 1 if pred_proba >= Config.CONFIDENCE_THRESHOLD else 0
            confidence = pred_proba if pred_class == 1 else (1 - pred_proba)
            classification = "Malignant" if pred_class == 1 else "Benign"

            prediction = {
                "classification": classification,
                "confidence": round(float(confidence), 4),
                "probability_malignant": round(float(pred_proba), 4),
                "probability_benign": round(float(1 - pred_proba), 4)
            }

            # Extract features for detailed response
            features = {
                "nodule_size": f"{patch.shape[1]}x{patch.shape[2]}x{patch.shape[3]}",
                "location": "Center (assuming nodule is centered)",
                "characteristics": [
                    "3D volumetric analysis",
                    "HU value normalization",
                    "Deep learning classification"
                ],
                "risk_factors": [
                    "Size and shape analysis",
                    "Density patterns",
                    "Border characteristics"
                ]
            }

            return PredictionResponse(
                classification=prediction["classification"],
                confidence=prediction["confidence"],
                probability_malignant=prediction["probability_malignant"],
                probability_benign=prediction["probability_benign"],
                features=features
            )

        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.remove(temp_path)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "message": "Lung Nodule AI Assistant API",
        "version": "1.0.0",
        "endpoints": {
            "GET /health": "Check API health",
            "POST /predict": "Predict nodule classification from NIfTI file"
        }
    }

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
