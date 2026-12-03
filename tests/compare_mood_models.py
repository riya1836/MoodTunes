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
    MOOD_WEIGHTS,
    MOOD_FEATURES
)


# --------------------------------------------------
# 1. LOAD DATA AND SAVED PREPROCESSING ARTIFACTS
# --------------------------------------------------

df = load_and_prepare_tracks(
    "data/raw/spotify_tracks_cleaned.csv"
)

kmeans, scaler, config = load_pipeline_artifacts(
    model_dir="models"
)

tempo_median = config["tempo_median"]

print("Dataset loaded:", df.shape)


# --------------------------------------------------
# 2. PREPARE STANDARDISED FEATURES
# --------------------------------------------------

X_scaled = transform_audio_features(
    df,
    scaler,
    tempo_median
)

# Features used by both approaches
old_features = ["energy", "valence"]

# Features used by the new model
new_features = MOOD_FEATURES


# --------------------------------------------------
# 3. ARTIST DIVERSITY SELECTION
# --------------------------------------------------

def select_diverse_songs(distances, df, top_n=5):

    ranked_indices = np.argsort(distances)

    selected = []
    skipped = []
    seen_artists = set()

    for index in ranked_indices:

        artists = {
            name.strip().casefold()
            for name in str(df.iloc[index]["artists"]).split(";")
        }

        if artists.isdisjoint(seen_artists):
            selected.append(index)
            seen_artists.update(artists)
        else:
            skipped.append(index)

        if len(selected) == top_n:
            break

    if len(selected) < top_n:
        for index in skipped:
            selected.append(index)

            if len(selected) == top_n:
                break

    return selected


# --------------------------------------------------
# 4. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_recommendations(
    mood,
    selected_indices,
    distances,
    df
):

    recommendations = df.iloc[selected_indices]

    profile = MOOD_PROFILES[mood]

    # Calculate absolute deviation from target features
    deviations = {}

    for feature in MOOD_FEATURES:

        deviations[feature] = np.mean(
            np.abs(
                recommendations[feature].values
                - profile[feature]
            )
        )

    # Count unique artists
    unique_artists = set()

    unique_artist_credits = recommendations["artists"].nunique()

    for artist_string in recommendations["artists"]:

        for artist in str(artist_string).split(";"):
            unique_artists.add(artist.strip().casefold())

    # Count unique genre labels
    unique_genres = set()

    for genres in recommendations["genres"]:

        if isinstance(genres, list):
            unique_genres.update(genres)

    print(
        f"DEBUG: {mood} | "
        f"Recommendations: {len(recommendations)} | "
        f"Unique artists: {len(unique_artists)}"
    )

    return {
        "Mood": mood,
        "Mean Distance": np.mean(distances[selected_indices]),
        "Artist Diversity": len(unique_artists),
        "Genre Diversity": len(unique_genres),
        "Unique Artist Credits": unique_artist_credits,
        "Feature Deviations": deviations
    }


# --------------------------------------------------
# 5. COMPARE BOTH MODELS
# --------------------------------------------------

results = []

for mood in MOOD_PROFILES:

    print(f"\nEvaluating: {mood}")

    profile = MOOD_PROFILES[mood]

    # Original two-feature model
    old_target = np.array([
        profile["energy"],
        profile["valence"]
    ])

    old_song_features = X_scaled[old_features].values

    old_distances = np.linalg.norm(
        old_song_features - scaler.transform(
            pd.DataFrame(
                [scaler.mean_],
                columns=config["audio_features"]
            ).assign(
                energy=profile["energy"],
                valence=profile["valence"]
            )
        )[:, [
            config["audio_features"].index("energy"),
            config["audio_features"].index("valence")
        ]],
        axis=1
    )

    old_indices = select_diverse_songs(
        old_distances,
        df,
        top_n=5
    )

    old_result = evaluate_recommendations(
        mood,
        old_indices,
        old_distances,
        df
    )

    old_result["Model"] = "Two-feature"
    results.append(old_result)

    # New weighted five-feature model
    weights = np.array([
        MOOD_WEIGHTS[mood][feature]
        for feature in new_features
    ])

    new_target = pd.DataFrame(
        [scaler.mean_],
        columns=config["audio_features"]
    )

    for feature in new_features:
        new_target.loc[0, feature] = profile[feature]

    new_target_scaled = scaler.transform(new_target)

    feature_indices = [
        config["audio_features"].index(feature)
        for feature in new_features
    ]

    new_target_scaled = new_target_scaled[:, feature_indices]

    new_song_features = X_scaled[new_features].values

    new_differences = new_song_features - new_target_scaled

    new_distances = np.sqrt(
        np.sum(weights * new_differences ** 2, axis=1)
    )

    new_indices = select_diverse_songs(
        new_distances,
        df,
        top_n=5
    )

    new_result = evaluate_recommendations(
        mood,
        new_indices,
        new_distances,
        df
    )

    new_result["Model"] = "Weighted five-feature"
    results.append(new_result)


# --------------------------------------------------
# 6. DISPLAY COMPARISON
# --------------------------------------------------

comparison_df = pd.DataFrame(results)

print("\n\nMODEL COMPARISON")
print("=" * 70)

print(
    comparison_df[
        [
            "Mood",
            "Model",
            "Mean Distance",
            "Artist Diversity",
            "Unique Artist Credits",
            "Genre Diversity"
        ]
    ].round(4).to_string(index=False)
)

print("\nFEATURE DEVIATIONS")

for _, row in comparison_df.iterrows():

    print(f"\n{row['Mood']} - {row['Model']}")

    for feature, deviation in row["Feature Deviations"].items():
        print(f"{feature}: {deviation:.4f}")
