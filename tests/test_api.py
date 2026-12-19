from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from api import create_app
from pipeline import FEATURES, build_pipeline, save_pipeline


@pytest.fixture
def listing():

    return {
        "latitude": 51.51,
        "longitude": -0.12,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt"
    }


def test_predict_endpoint(listing):

    mock_model = Mock()

    mock_model.predict.return_value = np.array([150.5])

    app = create_app(model=mock_model)

    listing["bedrooms"] = None

    with TestClient(app) as client:
        response = client.post("/predict", json=listing)

    assert response.status_code == 200
    assert response.json() == {"prediction": 150.5}

    mock_model.predict.assert_called_once()

    input_data = mock_model.predict.call_args.args[0]

    assert input_data.columns.tolist() == FEATURES
    assert len(input_data) == 1
    assert pd.isna(input_data.iloc[0]["bedrooms"])


def test_predict_invalid_request():

    mock_model = Mock()

    app = create_app(model=mock_model)

    with TestClient(app) as client:
        response = client.post("/predict", json={})

    assert response.status_code == 422

    mock_model.predict.assert_not_called()


def test_predict_with_saved_pipeline(listing, tmp_path):

    X = pd.DataFrame([
        listing,
        {
            **listing,
            "accommodates": 4,
            "bedrooms": 2.0,
            "beds": 2.0
        }
    ], columns=FEATURES)

    y = np.array([100.0, 200.0])

    pipeline = build_pipeline(
        n_estimators=5,
        max_depth=3,
        min_samples_leaf=1
    )

    pipeline.fit(X, y)

    model_path = tmp_path / "model.pkl"

    save_pipeline(pipeline, model_path)

    expected = float(pipeline.predict(X.iloc[[0]])[0])

    app = create_app(model_path=model_path)

    with TestClient(app) as client:
        response = client.post("/predict", json=listing)

    assert response.status_code == 200

    assert response.json()["prediction"] == pytest.approx(
        expected
    )
