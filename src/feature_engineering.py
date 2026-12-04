
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


AUDIO_FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo"
]


def prepare_audio_features(df):
    """
    Prepare audio features for model training.

    Steps:
    1. Select audio features.
    2. Convert tempo to numeric.
    3. Treat zero tempo values as missing.
    4. Replace missing tempo with the median.
    5. Scale all features using StandardScaler.
    """

    X = df[AUDIO_FEATURES].copy()

    # Convert tempo to numeric float values
    X["tempo"] = pd.to_numeric(
        X["tempo"], errors="coerce"
    ).astype("float64")

    # Treat zero tempo as missing
    X.loc[X["tempo"] == 0, "tempo"] = np.nan

    # Calculate median tempo for missing-value imputation
    tempo_median = X["tempo"].median()

    if pd.isna(tempo_median):
        raise ValueError("No valid tempo values available for imputation.")

    # Fill missing tempo values
    X["tempo"] = X["tempo"].fillna(float(tempo_median))

    # Scale audio features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_scaled = pd.DataFrame(
        X_scaled,
        columns=AUDIO_FEATURES,
        index=df.index
    )

    return X_scaled, scaler, tempo_median


def transform_audio_features(df, scaler, tempo_median):
    """
    Transform new audio data using an already-fitted scaler.

    The same tempo median and scaler from training are reused.
    """

    X = df[AUDIO_FEATURES].copy()

    # Convert tempo to numeric float values
    X["tempo"] = pd.to_numeric(
        X["tempo"], errors="coerce"
    ).astype("float64")

    # Treat zero tempo as missing
    X.loc[X["tempo"] == 0, "tempo"] = np.nan

    # Fill missing tempo using the training median
    X["tempo"] = X["tempo"].fillna(float(tempo_median))

    # Apply the existing scaler (do not fit again)
    X_scaled = scaler.transform(X)

    X_scaled = pd.DataFrame(
        X_scaled,
        columns=AUDIO_FEATURES,
        index=df.index
    )

    return X_scaled
