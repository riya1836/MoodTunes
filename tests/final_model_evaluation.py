
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.data_preprocessing import load_and_prepare_tracks
from src.clustering import load_pipeline_artifacts
from src.feature_engineering import transform_audio_features
from src.recommendation_engine import (
    MOOD_PROFILES,
    MOOD_FEATURES
)


# --------------------------------------------------
# 1. LOAD DATA AND MODEL ARTIFACTS
# --------------------------------------------------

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

print("Dataset loaded:", df.shape)
print("Saved model artifacts loaded successfully!")


# --------------------------------------------------
# 2. EXPERIMENTAL WEIGHT CONFIGURATIONS
# --------------------------------------------------

WEIGHT_EXPERIMENTS = {

    "Happy": {
        "Current": [1.0, 1.5, 1.3, 0.5, 0.5],
        "Balanced": [1.0, 1.0, 1.0, 1.0, 1.0],
        "Energy focused": [1.8, 1.0, 1.0, 0.4, 0.5]
    },

    "Calm": {
        "Current": [1.3, 1.0, 0.7, 1.5, 0.5],
        "Low energy focused": [2.0, 0.8, 0.5, 1.2, 0.5],
        "Acousticness focused": [0.8, 0.8, 0.5, 2.0, 0.4],
        "Balanced": [1.0, 1.0, 1.0, 1.0, 1.0]
    },

    "Sad": {
        "Current": [1.0, 1.5, 0.5, 1.0, 0.5],
        "Low energy focused": [2.0, 1.5, 0.4, 0.8, 0.4],
        "Acousticness focused": [0.8, 1.5, 0.4, 1.8, 0.4],
        "Balanced": [1.0, 1.0, 1.0, 1.0, 1.0]
    },

    "Energetic": {
        "Current": [1.5, 0.7, 1.0, 0.5, 1.3],
        "Tempo focused": [1.2, 0.5, 0.8, 0.3, 2.0],
        "Danceability focused": [1.2, 0.5, 2.0, 0.3, 1.0],
        "Balanced": [1.0, 1.0, 1.0, 1.0, 1.0]
    },

    "Focus": {
        "Current": [1.3, 0.5, 0.5, 1.3, 0.5],
        "Low energy focused": [2.0, 0.5, 0.4, 1.0, 0.4],
        "Balanced": [1.0, 1.0, 1.0, 1.0, 1.0]
    }
}


# --------------------------------------------------
# 3. PREPARE MOOD TARGETS
# --------------------------------------------------

FEATURE_INDICES = [
    config["audio_features"].index(feature)
    for feature in MOOD_FEATURES
]

SONG_FEATURES = X_scaled[MOOD_FEATURES].values

def get_scaled_target(mood):

    target = pd.DataFrame(
        [scaler.mean_],
        columns=config["audio_features"]
    )

    for feature in MOOD_FEATURES:
        target.loc[0, feature] = MOOD_PROFILES[mood][feature]

    target_scaled = scaler.transform(target)

    return target_scaled[:, FEATURE_INDICES]


# --------------------------------------------------
# 4. SELECT DIVERSE RECOMMENDATIONS
# --------------------------------------------------

def select_recommendations(distances, top_n=5):

    ranked_indices = np.argsort(distances)

    selected = []
    skipped = []

    seen_artists = set()
    seen_tracks = set()

    for index in ranked_indices:

        row = df.iloc[index]

        track_key = (
            str(row["track_name"]).strip().casefold(),
            str(row["artists"]).strip().casefold()
        )

        if track_key in seen_tracks:
            continue

        artists = {
            artist.strip().casefold()
            for artist in str(row["artists"]).split(";")
            if artist.strip()
        }

        seen_tracks.add(track_key)

        if artists.isdisjoint(seen_artists):
            selected.append(index)
            seen_artists.update(artists)
        else:
            skipped.append(index)

        if len(selected) == top_n:
            break

    # Fill remaining positions if necessary
    if len(selected) < top_n:

        for index in skipped:
            selected.append(index)

            if len(selected) == top_n:
                break

    return selected


# --------------------------------------------------
# 5. EVALUATE ONE CONFIGURATION
# --------------------------------------------------

def evaluate_configuration(mood, experiment, weights):

    target = get_scaled_target(mood)

    differences = SONG_FEATURES - target

    weights = np.array(weights)

    distances = np.sqrt(
        np.sum(weights * differences ** 2, axis=1)
    )

    selected_indices = select_recommendations(
        distances,
        top_n=5
    )

    recommendations = df.iloc[selected_indices]

    profile = MOOD_PROFILES[mood]

    deviations = {}

    for feature in MOOD_FEATURES:

        deviations[feature] = np.mean(
            np.abs(
                recommendations[feature].values
                - profile[feature]
            )
        )

    # Individual artist diversity
    unique_artists = set()

    for artist_string in recommendations["artists"]:

        for artist in str(artist_string).split(";"):
            if artist.strip():
                unique_artists.add(artist.strip().casefold())

    # Genre diversity
    unique_genres = set()

    for genres in recommendations["genres"]:

        if isinstance(genres, list):
            unique_genres.update(genres)

    result = {
        "Mood": mood,
        "Experiment": experiment,
        "Mean Distance": np.mean(distances[selected_indices]),
        "Artist Diversity": len(unique_artists),
        "Genre Diversity": len(unique_genres),
        "Mean Popularity": recommendations["popularity"].mean(),
        "Median Popularity": recommendations["popularity"].median(),
        "Recommendations": " | ".join(
            recommendations["track_name"].astype(str)
        )
    }

    for feature, deviation in deviations.items():
        result[f"{feature} Deviation"] = deviation

    return result


# --------------------------------------------------
# 6. RUN ALL EXPERIMENTS
# --------------------------------------------------

results = []

for mood, experiments in WEIGHT_EXPERIMENTS.items():

    print(f"\nEvaluating mood: {mood}")

    for experiment, weights in experiments.items():

        result = evaluate_configuration(
            mood,
            experiment,
            weights
        )

        results.append(result)

        print(
            f"{experiment}: "
            f"Artist diversity = {result['Artist Diversity']}, "
            f"Genre diversity = {result['Genre Diversity']}"
        )


# --------------------------------------------------
# 7. DISPLAY FINAL RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

display_columns = [
    "Mood",
    "Experiment",
    "Artist Diversity",
    "Genre Diversity",
    "Mean Popularity",
    "Median Popularity"
]

for feature in MOOD_FEATURES:
    display_columns.append(f"{feature} Deviation")

print("\n\nFINAL MOODTUNES MODEL EVALUATION")
print("=" * 90)

print(
    results_df[display_columns]
    .round(4)
    .to_string(index=False)
)


# --------------------------------------------------
# 8. SAVE RESULTS
# --------------------------------------------------

output_dir = PROJECT_ROOT / "data" / "processed"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "final_model_evaluation.csv"

results_df.to_csv(output_file, index=False)

print("\nEvaluation saved to:")
print(output_file)
