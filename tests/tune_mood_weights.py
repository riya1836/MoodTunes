import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.data_preprocessing import load_and_prepare_tracks
from src.clustering import load_pipeline_artifacts
from src.feature_engineering import transform_audio_features
from src.recommendation_engine import MOOD_PROFILES, MOOD_FEATURES


# Load data
df = load_and_prepare_tracks(
    "data/raw/spotify_tracks_cleaned.csv"
)

kmeans, scaler, config = load_pipeline_artifacts(
    model_dir="models"
)

tempo_median = config["tempo_median"]

X_scaled = transform_audio_features(
    df, scaler, tempo_median
)

# Experiment with Happy mood
mood = "Focus"
profile = MOOD_PROFILES[mood]

features = MOOD_FEATURES

# Different weight configurations
weight_experiments = {
    "Current": [1.3, 0.5, 0.5, 1.3, 0.5],

    "Low energy focused": [2.0, 0.5, 0.4, 1.0, 0.4],

    "Acousticness focused": [1.0, 0.4, 0.4, 2.0, 0.4],

    "Balanced": [1.0, 1.0, 1.0, 1.0, 1.0],

    "Instrumental exploration": [1.0, 0.5, 0.4, 1.5, 0.4]
}

# Construct target
target = pd.DataFrame(
    [scaler.mean_],
    columns=config["audio_features"]
)

for feature in features:
    target.loc[0, feature] = profile[feature]

target_scaled = scaler.transform(target)

feature_indices = [
    config["audio_features"].index(feature)
    for feature in features
]

target_scaled = target_scaled[:, feature_indices]

song_features = X_scaled[features].values

results = []

for experiment, weight_values in weight_experiments.items():

    weights = np.array(weight_values)

    differences = song_features - target_scaled

    distances = np.sqrt(
        np.sum(weights * differences ** 2, axis=1)
    )

    ranked_indices = np.argsort(distances)

    top_indices = []
    seen_tracks = set()

    for index in ranked_indices:

        track_name = str(
            df.iloc[index]["track_name"]
        ).strip().casefold()

        artists = str(
            df.iloc[index]["artists"]
        ).strip().casefold()

        track_key = (track_name, artists)

        if track_key not in seen_tracks:
            top_indices.append(index)
            seen_tracks.add(track_key)

        if len(top_indices) == 5:
            break

    top_indices = np.array(top_indices)

    recommendations = df.iloc[top_indices]

    deviations = {}

    for feature in features:
        deviations[feature] = np.mean(
            np.abs(
                recommendations[feature].values
                - profile[feature]
            )
        )

    results.append({
        "Experiment": experiment,
        "Mean Distance": np.mean(distances[top_indices]),
        "Energy Deviation": deviations["energy"],
        "Valence Deviation": deviations["valence"],
        "Danceability Deviation": deviations["danceability"],
        "Acousticness Deviation": deviations["acousticness"],
        "Mean Popularity": recommendations["popularity"].mean(),
        "Median Popularity": recommendations["popularity"].median(),
        "Tempo Deviation": deviations["tempo"]
    })

    print(f"\n{experiment}")
    print(
        recommendations[
            ["track_name", "artists"]
        ].to_string(index=False)
    )

print("\n\nWEIGHT EXPERIMENT RESULTS")

results_df = pd.DataFrame(results)

print(results_df.round(4).to_string(index=False))
