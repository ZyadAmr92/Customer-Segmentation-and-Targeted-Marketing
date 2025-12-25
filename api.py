from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from joblib import load
import pandas as pd
import numpy as np
import os

# --- Configuration ---
MODEL_PATH = 'final_mbkmeans_model.joblib'
SCALER_PATH = 'scaler.joblib'
FEATURES_PATH = 'selected_features.txt'

# --- Load Assets ---
try:
    model = load(MODEL_PATH)
    scaler = load(SCALER_PATH)
    with open(FEATURES_PATH, 'r') as f:
        selected_features = [line.strip() for line in f.readlines()]
    print("Model, Scaler, and Features loaded successfully.")
except FileNotFoundError as e:
    print(f"Error loading assets: {e}. Ensure model_training.py was run.")
    model, scaler, selected_features = None, None, None
except Exception as e:
    print(f"An unexpected error occurred during asset loading: {e}")
    model, scaler, selected_features = None, None, None

# --- FastAPI App Initialization ---
app = FastAPI(
    title="Customer Segmentation Prediction API",
    description="Real-time API for predicting customer segment and providing marketing recommendations.",
    version="1.0.0"
)

# --- Pydantic Input Model (based on data_processing.py features) ---
class CustomerData(BaseModel):
    Age: int = Field(..., ge=18, description="Customer's age.")
    Income: float = Field(..., ge=0, description="Customer's annual income.")
    Spending: float = Field(..., ge=0, description="Customer's total annual spending.")
    Transactions: int = Field(..., ge=1, description="Number of transactions per year.")
    Loyalty_Score: float = Field(..., ge=0, le=5, description="Customer loyalty score (0-5).")
    Satisfaction_Score: float = Field(..., ge=0, le=5, description="Customer satisfaction score (0-5).")

# --- Helper Function for Recommendations ---
def get_marketing_recommendations(segment_id: int) -> dict:
    """Provides tailored marketing recommendations based on the predicted segment."""
    recommendations = {
        0: {
            "segment_name": "High-Value Spenders",
            "description": "These customers have high income and high spending. They are likely your most profitable segment.",
            "actions": ["Offer premium product upgrades.", "Invite to exclusive loyalty programs.", "Personalized, high-touch communication."]
        },
        1: {
            "segment_name": "Budget-Conscious Loyalists",
            "description": "Low income and spending, but high loyalty. They value discounts and stable relationships.",
            "actions": ["Focus on retention with loyalty rewards.", "Send targeted discounts and coupons.", "Promote value-for-money bundles."]
        },
        2: {
            "segment_name": "Average Older Customers",
            "description": "Older demographic with average spending habits. May respond well to traditional marketing.",
            "actions": ["Focus on ease of use and reliable service.", "Target with retirement or family-oriented products.", "Use email and direct mail campaigns."]
        },
        # Add more recommendations as the model evolves (e.g., for segments 3, 4, etc.)
        "default": {
            "segment_name": "Unclassified/New Customer",
            "description": "A new or unclassified customer. Use initial offers to gather more data.",
            "actions": ["Welcome email with a small first-purchase discount.", "Survey to understand preferences."]
        }
    }
    return recommendations.get(segment_id, recommendations["default"])

# --- Prediction Endpoint ---
@app.post("/predict", tags=["Prediction"])
def predict_segment(customer: CustomerData):
    """
    Accepts new customer data, predicts the cluster segment, and returns
    marketing recommendations.
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model assets not loaded. Check server logs.")

    # 1. Convert input to DataFrame
    input_df = pd.DataFrame([customer.model_dump()])
    
    # 2. Feature Engineering (must match training data)
    input_df['Spending_Per_Transaction'] = input_df['Spending'] / input_df['Transactions']
    input_df['Income_Spending_Ratio'] = input_df['Spending'] / input_df['Income']
    
    # 3. Scale the data
    # We must ensure the input features are in the same order as the scaler expects
    full_features = input_df.columns.tolist()
    scaled_data = scaler.transform(input_df[full_features])
    scaled_df = pd.DataFrame(scaled_data, columns=full_features)
    
    # 4. Select features used for training
    final_input = scaled_df[selected_features]
    
    # 5. Predict the cluster
    # MiniBatchKMeans does not provide confidence scores directly,
    # so we'll use the distance to the centroid as a proxy for confidence/fit.
    
    # Predict the label
    segment_id = int(model.predict(final_input)[0])
    
    # Calculate distance to the predicted centroid (proxy for confidence)
    centroid = model.cluster_centers_[segment_id]
    distance = np.linalg.norm(final_input.iloc[0].values - centroid)
    
    # Simple inverse distance normalization for a "confidence" score (0 to 1)
    # Lower distance means higher confidence (closer to centroid)
    # This is a heuristic and should be documented as such.
    max_distance = np.max(model.transform(final_input)) # Max distance in the batch
    confidence = 1.0 - (distance / (max_distance + 1e-6))
    confidence = max(0.0, min(1.0, confidence)) # Clamp between 0 and 1
    
    # 6. Get recommendations
    recommendations = get_marketing_recommendations(segment_id)
    
    return {
        "predicted_segment_id": segment_id,
        "segment_name": recommendations["segment_name"],
        "confidence_score": round(confidence, 4),
        "distance_to_centroid": round(distance, 4),
        "marketing_recommendations": recommendations["actions"]
    }

# --- Root Endpoint ---
@app.get("/", tags=["Health Check"])
def read_root():
    return {"message": "Customer Segmentation API is running."}

# To run the API: uvicorn api:app --host 0.0.0.0 --port 8000
# We will not run it now, but the code is ready.
