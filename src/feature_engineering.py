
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
    Select, clean and standardise audio features.

    Returns:
        X_scaled: Standardised audio features
        scaler: Fitted StandardScaler
        tempo_median: Median tempo used for imputation
    """

    # Select continuous audio features
    X = df[AUDIO_FEATURES].copy()

    # Mark invalid tempo values
    X["tempo"] = X["tempo"].replace(0, np.nan)

    # Calculate median tempo
    tempo_median = X["tempo"].median()

    # Fill missing tempo values
    X["tempo"] = X["tempo"].fillna(tempo_median)

    # Standardise features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Preserve column names and indices
    X_scaled = pd.DataFrame(
        X_scaled,
        columns=AUDIO_FEATURES,
        index=df.index
    )

    return X_scaled, scaler, tempo_median


def transform_audio_features(df, scaler, tempo_median):
    """
    Transform audio features using previously fitted
    preprocessing parameters.
    """

    X = df[AUDIO_FEATURES].copy()

    X["tempo"] = X["tempo"].replace(0, np.nan)
    X["tempo"] = X["tempo"].fillna(tempo_median)

    X_scaled = scaler.transform(X)

    return pd.DataFrame(
        X_scaled,
        columns=AUDIO_FEATURES,
        index=df.index
    )
