import io
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field
from fastapi.responses import StreamingResponse


app = FastAPI()


# Load trained model and feature names

model = joblib.load("house_model.joblib")
features = joblib.load("house_features.joblib")


# INPUT SCHEMA

class HouseFeatures(BaseModel):
    MedInc: float = Field(gt=0, description="Median income")
    HouseAge: float = Field(ge=0, description="House age")
    AveRooms: float = Field(gt=0, description="Average rooms")
    AveBedrms: float = Field(gt=0, description="Average bedrooms")
    Population: float = Field(gt=0, description="Average population")
    AveOccup: float = Field(gt=0, description="Average occupancy")
    Latitude: float = Field(ge=32, le=42, description="Latitude")
    Longitude: float = Field(ge=-125, le=-114, description="Longitude")


# HOME

@app.get("/")
def home():
    return {
        "message": "House Price Prediction API",
        "status": "running"
    }


# HEALTH CHECK

@app.get("/health")
def health():
    return {
        "status": "running",
        "model": "RandomForestRegressor",
        "features": features,
        "avg_error": "$54,454"
    }


# PREDICTION

@app.post("/predict")
def predict(house: HouseFeatures):

    try:

        input_data = pd.DataFrame([{
            "MedInc": house.MedInc,
            "HouseAge": house.HouseAge,
            "AveRooms": house.AveRooms,
            "AveBedrms": house.AveBedrms,
            "Population": house.Population,
            "AveOccup": house.AveOccup,
            "Latitude": house.Latitude,
            "Longitude": house.Longitude
        }])

        # Make prediction
        predicted = model.predict(input_data)[0]

        # Convert prediction to dollars
        price_usd = predicted * 100000

        return {
            "predicted_price": f"${price_usd:,.0f}",
            "predicted_price_short": f"${predicted:.2f} hundred thousands",
            "confidence_range": (
                f"${price_usd - 39000:,.0f} "
                f"to ${price_usd + 39000:,.0f}"
            )
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# FILE UPLOADING DATA

@app.post("/predict-file")
async def predict_file(file: UploadFile = File(...)):

    try:

        # Check CSV file
        if not file.filename.endswith(".csv"):
            raise HTTPException(
                status_code=400,
                detail="Upload CSV file"
            )

        # Read uploaded file
        contents = await file.read()

        # Convert bytes to DataFrame
        df = pd.read_csv(io.BytesIO(contents))

        # Required columns
        required_columns = [
            "MedInc",
            "HouseAge",
            "AveRooms",
            "AveBedrms",
            "Population",
            "AveOccup",
            "Latitude",
            "Longitude"
        ]

        # Check missing columns
        missing_columns = [
            col
            for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise HTTPException(
                status_code=400,
                detail=f"Columns missing: {missing_columns}"
            )

        # Check empty file
        if len(df) == 0:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file has no data rows"
            )

        # Make predictions
        predictions = model.predict(df[required_columns])

        # Convert prediction to USD
        predictions_usd = predictions * 100000

        # Add predictions to DataFrame
        df["predicted_price_usd"] = predictions_usd

        # Format predictions
        df["predicted_price_usd"] = df["predicted_price_usd"].apply(
            lambda x: f"${x:,.0f}"
        )

        # Convert DataFrame to CSV
        output = df.to_csv(index=False)

        # Return CSV file
        return StreamingResponse(
            io.StringIO(output),
            media_type="text/csv",
            headers={
                "Content-Disposition":
                    "attachment; filename=file_uploading_data.csv"
            }
        )

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )