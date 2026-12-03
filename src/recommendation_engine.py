import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
import joblib
from src.feature_engineering import (
    AUDIO_FEATURES,
    transform_audio_features
)

def recommend_similar_songs(
    track_name,
    artist_name,
    df,
    X_scaled,
    top_n=10
):
    """
    Recommend songs similar to a selected track
    using cosine similarity.
    """

    # Find the selected song using its name and artist
    matches = df[
        (df["track_name"].str.lower() == track_name.lower()) &
        (df["artists"].str.lower().str.contains(
            artist_name.lower(), regex=False
        ))
    ]

    # Handle songs that are not found
    if matches.empty:
        raise ValueError("Song and artist combination not found.")

    # Handle multiple matching tracks
    if len(matches) > 1:
        raise ValueError(
            "Multiple matching tracks found. Please refine your search."
        )

    # Get the index of the selected song
    song_index = matches.index[0]

    # Calculate cosine similarity
    song_vector = X_scaled.loc[[song_index]]
    similarity_scores = cosine_similarity(
        song_vector, X_scaled
    )[0]

    # Sort songs by similarity
    ranked_indices = similarity_scores.argsort()[::-1]

    # Exclude the selected song itself
    ranked_indices = ranked_indices[ranked_indices != song_index]

    # Select top recommendations
    recommended_indices = ranked_indices[:top_n]

    # Prepare recommendation results
    results = df.loc[
        recommended_indices,
        ["track_id", "track_name", "artists", "genres"]
    ].copy()

    results["similarity_score"] = similarity_scores[recommended_indices]

    return results.reset_index(drop=True)



def explain_recommendation(selected_track, recommended_track):
    """
    Explain a song recommendation using the closest
    matching audio features.
    """

    features = {
        "energy": ("energy level", 0.10),
        "danceability": ("danceability", 0.10),
        "valence": ("musical positivity", 0.10),
        "acousticness": ("acoustic character", 0.10),
        "tempo": ("tempo", 15)
    }

    similarities = []

    for feature, (description, threshold) in features.items():

        selected_value = selected_track[feature]
        recommended_value = recommended_track[feature]

        difference = abs(selected_value - recommended_value)

        if difference <= threshold:
            similarities.append((difference / threshold, description))

    if not similarities:
        return (
            "This recommendation has a similar overall "
            "audio profile to your selected track."
        )

    # Show the three closest matching features first.
    similarities.sort(key=lambda item: item[0])

    strongest_matches = [
        description for _, description in similarities[:3]
    ]

    if len(strongest_matches) == 1:
        explanation = strongest_matches[0]
    elif len(strongest_matches) == 2:
        explanation = (
            f"{strongest_matches[0]} and {strongest_matches[1]}"
        )
    else:
        explanation = (
            ", ".join(strongest_matches[:-1])
            + " and "
            + strongest_matches[-1]
        )

    return (
        f"Recommended because it has a similar {explanation} "
        "to your selected track."
    )




MOOD_PROFILES = {
    "Happy": {
        "energy": 0.75,
        "valence": 0.85,
        "danceability": 0.70,
        "acousticness": 0.20,
        "tempo": 120
    },

    "Calm": {
        "energy": 0.27,
        "valence": 0.64,
        "danceability": 0.60,
        "acousticness": 0.84,
        "tempo": 119
    },

    "Sad": {
        "energy": 0.30,
        "valence": 0.20,
        "danceability": 0.49,
        "acousticness": 0.76,
        "tempo": 111
    },

    "Energetic": {
        "energy": 0.90,
        "valence": 0.65,
        "danceability": 0.58,
        "acousticness": 0.03,
        "tempo": 126
    },

    "Focus": {
        "energy": 0.21,
        "valence": 0.40,
        "danceability": 0.52,
        "acousticness": 0.88,
        "tempo": 112
    }
}


MOOD_WEIGHTS = {
    "Happy": {
        "energy": 1.0,
        "valence": 1.5,
        "danceability": 1.3,
        "acousticness": 0.5,
        "tempo": 0.5
    },

    "Calm": {
        "energy": 1.3,
        "valence": 1.0,
        "danceability": 0.7,
        "acousticness": 1.5,
        "tempo": 0.5
    },

    "Sad": {
        "energy": 1.0,
        "valence": 1.5,
        "danceability": 0.5,
        "acousticness": 1.0,
        "tempo": 0.5
    },

    "Energetic": {
        "energy": 1.5,
        "valence": 0.7,
        "danceability": 1.0,
        "acousticness": 0.5,
        "tempo": 1.3
    },

    "Focus": {
        "energy": 1.3,
        "valence": 0.5,
        "danceability": 0.5,
        "acousticness": 1.3,
        "tempo": 0.5
    }
}

MOOD_FEATURES = [
    "energy",
    "valence",
    "danceability",
    "acousticness",
    "tempo"
]


def recommend_by_mood(
    mood,
    df,
    top_n=10,
    scaler=None,
    tempo_median=None
):
    """
    Recommend songs using weighted multi-feature
    Euclidean distance and artist diversity.

    Uses previously fitted preprocessing parameters.
    """

    if mood not in MOOD_PROFILES:
        raise ValueError(
            f"Invalid mood. Choose from: {list(MOOD_PROFILES.keys())}"
        )

    if top_n <= 0:
        raise ValueError("top_n must be greater than zero.")

    if scaler is None or tempo_median is None:
        raise ValueError(
            "A fitted scaler and tempo median must be provided."
        )

    profile = MOOD_PROFILES[mood]
    weights = MOOD_WEIGHTS[mood]

    # Transform using the original fitted scaler
    X_scaled = transform_audio_features(
        df,
        scaler,
        tempo_median
    )

    # Select only the features used by the mood model
    song_features = X_scaled[MOOD_FEATURES].values

    # Prepare a complete target profile using training means
    target_df = pd.DataFrame(
        [scaler.mean_],
        columns=AUDIO_FEATURES
    )

    # Replace the relevant features with mood target values
    for feature, value in profile.items():
        target_df.loc[0, feature] = value

    # Scale using the previously fitted scaler
    target_scaled = scaler.transform(target_df)

    # Keep only mood-related features
    target_scaled = pd.DataFrame(
        target_scaled,
        columns=AUDIO_FEATURES
    )[MOOD_FEATURES].values

    # Calculate weighted Euclidean distance
    weight_values = np.array(
        [weights[feature] for feature in MOOD_FEATURES]
    )

    differences = song_features - target_scaled

    distances = np.sqrt(
        np.sum(
            weight_values * (differences ** 2),
            axis=1
        )
    )

    # Rank songs by distance
    ranked_indices = distances.argsort()

    selected_indices = []
    skipped_indices = []
    seen_artists = set()

    # First pass: prioritise artist diversity
    for index in ranked_indices:

        artist = {
            name.strip().casefold()
            for name in str(df.iloc[index]["artists"]).split(";")
        }

        if artist.isdisjoint(seen_artists):
            selected_indices.append(index)
            seen_artists.update(artist)
        else:
            skipped_indices.append(index)

        if len(selected_indices) == top_n:
            break

    # Second pass: fill remaining slots
    if len(selected_indices) < top_n:

        for index in skipped_indices:
            selected_indices.append(index)

            if len(selected_indices) == top_n:
                break

    # Prepare results
    results = df.iloc[selected_indices][
        [
            "track_id",
            "track_name",
            "artists",
            "genres",
            "energy",
            "valence",
            "danceability",
            "acousticness",
            "tempo"
        ]
    ].copy()

    results["mood_distance"] = distances[selected_indices]

    return results.reset_index(drop=True)
