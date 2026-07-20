#!/usr/bin/env python3
"""
FastAPI Server for Demand Forecasting Service
"""

import sys
import os
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
import uvicorn

# Ensure the scripts directory is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from forecasting import forecast_demand, get_db_connection

app = FastAPI(
    title="FoodIQ Demand Forecasting Service",
    description="API for time-series demand forecasting using Prophet",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ForecastPoint(BaseModel):
    date: str
    quantity: float

class ItemForecastResponse(BaseModel):
    item_id: str
    horizon_days: int
    predictions: List[ForecastPoint]

class BulkForecastItem(BaseModel):
    item_id: str
    item_label: str
    item_type: str
    predictions: List[ForecastPoint]

class BulkForecastResponse(BaseModel):
    status: str
    count: int
    forecasts: List[BulkForecastItem]

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.get("/forecast", response_model=ItemForecastResponse)
def get_forecast(
    item_id: str = Query(..., description="The unique ID of the product variant or thali"),
    horizon_days: int = Query(14, ge=1, le=90, description="Forecast horizon in days")
):
    """
    Returns the daily demand forecast for a specific item over the specified horizon.
    """
    try:
        preds = forecast_demand(item_id, horizon_days)
        if not preds:
            raise HTTPException(status_code=404, detail=f"No data or forecast found for item {item_id}")
        
        points = [ForecastPoint(date=d, quantity=q) for d, q in preds]
        return ItemForecastResponse(
            item_id=item_id,
            horizon_days=horizon_days,
            predictions=points
        )
    except ValueError as ve:
        raise HTTPException(status_code=404, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal forecasting error: {str(e)}")

@app.post("/forecast/trigger", response_model=BulkForecastResponse)
def trigger_bulk_forecast(
    horizon_days: int = Query(14, ge=1, le=30, description="Forecast horizon in days")
):
    """
    Runs the demand forecasting model for all items present in the system,
    and returns a structured payload suitable for synchronization with the Django admin.
    """
    conn = get_db_connection()
    items = []
    try:
        with conn.cursor() as cur:
            # Fetch top 8 items by order volume in the analytics view
            cur.execute("""
                SELECT item_id::text, item_label, item_type
                FROM ml.analytics_view
                GROUP BY item_id, item_label, item_type
                ORDER BY COUNT(*) DESC
                LIMIT 8;
            """)
            items = cur.fetchall()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")
    finally:
        conn.close()

    if not items:
        return BulkForecastResponse(status="empty", count=0, forecasts=[])

    bulk_forecasts = []
    
    # Process each item
    for item_id, item_label, item_type in items:
        try:
            # Generate the forecast
            preds = forecast_demand(item_id, horizon_days)
            if preds:
                points = [ForecastPoint(date=d, quantity=q) for d, q in preds]
                bulk_forecasts.append(BulkForecastItem(
                    item_id=item_id,
                    item_label=item_label,
                    item_type=item_type,
                    predictions=points
                ))
        except Exception as e:
            # Log error and skip failed item to keep service resilient
            print(f"Skipping forecasting for item {item_label} ({item_id}) due to error: {e}")
            continue

    return BulkForecastResponse(
        status="success",
        count=len(bulk_forecasts),
        forecasts=bulk_forecasts
    )

if __name__ == "__main__":
    uvicorn.run("api:app", host="127.0.0.1", port=8001, reload=False)
