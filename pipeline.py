import pickle

import boto3
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor


S3_ENDPOINT = "https://storage.yandexcloud.net"
S3_REGION = "ru-central1"
S3_BUCKET = "mlops26-course-bucket"
S3_KEY = "prepared/listings.csv"


NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights"
]

CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# Чтение данных из S3
def read_s3_csv(bucket=S3_BUCKET, key=S3_KEY, client=None):

    if client is None:
        client = boto3.client(
            "s3",
            endpoint_url=S3_ENDPOINT,
            region_name=S3_REGION
        )

    response = client.get_object(Bucket=bucket, Key=key)

    with response["Body"] as body:
        return pd.read_csv(body)


# Подготовка данных
def prepare_data(df):

    df_clean = df.drop_duplicates().reset_index(drop=True)

    X = df_clean[FEATURES].copy()
    y = df_clean["price"].copy()
    groups = df_clean["listing_id"].copy()

    return X, y, groups


# Создание Pipeline
def build_pipeline(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=3,
    random_state=42
):

    numeric_transformer = SimpleImputer(
        strategy="median"
    )

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES)
        ],
        sparse_threshold=1.0
    )

    regressor = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=-1
    )

    model = TransformedTargetRegressor(
        regressor=regressor,
        func=np.log1p,
        inverse_func=np.expm1
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


# Сохранение обученного Pipeline
def save_pipeline(pipeline, path="model.pkl"):

    with open(path, "wb") as file:
        pickle.dump(pipeline, file)


# Загрузка обученного Pipeline
def load_pipeline(path="model.pkl"):

    with open(path, "rb") as file:
        return pickle.load(file)
