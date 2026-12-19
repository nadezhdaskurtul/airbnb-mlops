from contextlib import asynccontextmanager

import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

from pipeline import FEATURES, NUMERIC_FEATURES, load_pipeline


# Входные признаки для получения предсказания
class ListingFeatures(BaseModel):

    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


# Создание FastAPI-приложения
def create_app(model=None, model_path="model.pkl"):

    @asynccontextmanager
    async def lifespan(app: FastAPI):

        if model is None:
            app.state.model = load_pipeline(model_path)
        else:
            app.state.model = model

        yield

    app = FastAPI(
        title="Airbnb Price Prediction API",
        lifespan=lifespan
    )

    @app.post("/predict")
    def predict(listing: ListingFeatures):

        data = pd.DataFrame(
            [listing.model_dump()],
            columns=FEATURES
        )

        data[NUMERIC_FEATURES] = data[NUMERIC_FEATURES].astype(float)

        prediction = app.state.model.predict(data)[0]

        return {
            "prediction": float(prediction)
        }

    return app


app = create_app()
