from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from pipeline import (
    FEATURES,
    NUMERIC_FEATURES,
    read_s3_csv,
    prepare_data,
    build_pipeline,
    save_pipeline,
    load_pipeline
)


@pytest.fixture
def sample_data():

    df = pd.DataFrame({
        "listing_id": [1, 2, 3, 4],
        "latitude": [51.51, 51.52, 51.49, 51.53],
        "longitude": [-0.12, -0.15, -0.10, -0.18],
        "accommodates": [2, 4, 2, 6],
        "bathrooms": [1.0, 2.0, 1.0, 2.0],
        "bedrooms": [1.0, 2.0, np.nan, 3.0],
        "beds": [1.0, 2.0, np.nan, 3.0],
        "minimum_nights": [1, 2, 3, 2],
        "neighbourhood_cleansed": [
            "Westminster", "Camden", "Camden", "Westminster"
        ],
        "property_type": [
            "Entire rental unit", "Entire home",
            "Entire rental unit", "Entire home"
        ],
        "room_type": [
            "Entire home/apt", "Entire home/apt",
            "Private room", "Entire home/apt"
        ],
        "price": [100.0, 200.0, 80.0, 300.0]
    })


    return pd.concat(
        [df, df.iloc[[0]]],
        ignore_index=True
    )



def test_read_s3_csv(sample_data):

    mock_client = Mock()

    mock_client.get_object.return_value = {
        "Body": BytesIO(
            sample_data.to_csv(index=False).encode("utf-8")
        )
    }

    result = read_s3_csv(
        bucket="test-bucket",
        key="test.csv",
        client=mock_client
    )

    pd.testing.assert_frame_equal(
        result,
        sample_data,
        check_dtype=False
    )

    mock_client.get_object.assert_called_once_with(
        Bucket="test-bucket",
        Key="test.csv"
    )



def test_prepare_data(sample_data):

    X, y, groups = prepare_data(sample_data)

    assert len(X) == 4
    assert len(y) == 4
    assert groups.nunique() == 4

    assert X.columns.tolist() == FEATURES
    assert "price" not in X.columns
    assert "listing_id" not in X.columns

    assert y.tolist() == [100.0, 200.0, 80.0, 300.0]



def test_pipeline_predictions(sample_data):

    X, y, _ = prepare_data(sample_data)

    pipeline = build_pipeline(
        n_estimators=5,
        max_depth=3,
        min_samples_leaf=1
    )

    pipeline.fit(X, y)


    transformed = pipeline.named_steps[
        "preprocessor"
    ].transform(X)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] > len(NUMERIC_FEATURES)
    assert np.isfinite(transformed).all()


    X_new = X.copy()

    X_new.loc[
        X_new.index[0],
        "neighbourhood_cleansed"
    ] = "Unknown district"

    predictions = pipeline.predict(X_new)

    assert len(predictions) == len(X_new)
    assert np.isfinite(predictions).all()
    assert (predictions > 0).all()



def test_save_load_pipeline(sample_data, tmp_path):

    X, y, _ = prepare_data(sample_data)

    pipeline = build_pipeline(
        n_estimators=5,
        max_depth=3,
        min_samples_leaf=1
    )

    pipeline.fit(X, y)

    original_predictions = pipeline.predict(X)

    model_path = tmp_path / "model.pkl"

    save_pipeline(pipeline, model_path)

    assert model_path.exists()

    loaded_pipeline = load_pipeline(model_path)

    loaded_predictions = loaded_pipeline.predict(X)

    np.testing.assert_allclose(
        original_predictions,
        loaded_predictions
    )
