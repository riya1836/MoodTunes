
import re
import unicodedata

import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity


def _is_missing_scalar(value):
    """Return True only when value is a scalar pandas/NumPy missing value."""
    if value is None:
        return True

    missing = pd.isna(value)
    return isinstance(missing, (bool, np.bool_)) and bool(missing)


def _normalize_track_text(value):
    """Normalize a title or artist name for duplicate-track comparison."""
    if _is_missing_scalar(value):
        return ""

    normalized = unicodedata.normalize("NFKC", str(value)).casefold()
    normalized = re.sub(r"[^\w]+", " ", normalized, flags=re.UNICODE)
    return " ".join(normalized.split())


def _track_identity(track_name, artists):
    """Identify a recording by normalized title and primary artist."""
    normalized_title = _normalize_track_text(track_name)
    artist_text = "" if _is_missing_scalar(artists) else str(artists)
    primary_artist = artist_text.split(";")[0].strip()
    return normalized_title, _normalize_track_text(primary_artist)

from src.feature_engineering import (
    AUDIO_FEATURES,
    transform_audio_features
)


# ============================================================
# 1. SIMILAR-SONG RECOMMENDATIONS
# ============================================================

def _genre_tokens(value):
    """Convert a genre field into normalized individual genre labels."""
    if _is_missing_scalar(value):
        return set()

    # Support both delimited strings and list-like genre values.
    if isinstance(value, (list, tuple, set, np.ndarray, pd.Series)):
        raw_parts = list(value)
    else:
        raw_parts = re.split(r"[;,|/]+", str(value))

    parts = [
        part for part in raw_parts
        if not _is_missing_scalar(part)
    ]
    return {
        _normalize_track_text(part)
        for part in parts
        if _normalize_track_text(part)
    }


def recommend_similar_songs(
    track_id,
    df,
    X_scaled,
    top_n=10
):
    """
    Recommend distinct songs using a hybrid of genre overlap and audio
    feature similarity.

    The exact selected row is found by track_id. Candidates sharing at least
    one genre with the selected track are ranked before candidates with no
    genre overlap. Within each group, stronger genre overlap and then higher
    cosine audio similarity are preferred. If there are too few genre matches,
    the function broadens to audio-similar tracks to fill the requested list.
    """

    if top_n <= 0:
        raise ValueError("top_n must be greater than zero.")

    required_columns = {"track_id", "track_name", "artists"}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_columns)}"
        )

    if len(df) != len(X_scaled):
        raise ValueError(
            "Dataset and scaled feature matrix must have equal lengths."
        )

    genre_column = "genres" if "genres" in df.columns else (
        "track_genre" if "track_genre" in df.columns else None
    )

    matches = np.flatnonzero(
        df["track_id"].astype(str).to_numpy() == str(track_id)
    )

    if len(matches) == 0:
        raise ValueError("Selected track was not found.")
    if len(matches) > 1:
        raise ValueError("Track ID is not unique in the dataset.")

    song_position = int(matches[0])
    feature_matrix = np.asarray(X_scaled, dtype=float)

    if feature_matrix.ndim != 2 or feature_matrix.shape[1] == 0:
        raise ValueError("Scaled audio features must be a non-empty 2D matrix.")
    if len(feature_matrix) != len(df):
        raise ValueError(
            "Dataset and scaled feature matrix must have equal lengths."
        )
    if not np.isfinite(feature_matrix).all():
        raise ValueError("Scaled audio features contain invalid values.")

    song_vector = feature_matrix[song_position].reshape(1, -1)
    similarity_scores = cosine_similarity(song_vector, feature_matrix)[0]

    selected = df.iloc[song_position]
    selected_identity = _track_identity(
        selected["track_name"], selected["artists"]
    )
    selected_genres = (
        _genre_tokens(selected[genre_column]) if genre_column else set()
    )

    # Build candidates with genre overlap and audio similarity metadata.
    candidates = []
    for position, (_, candidate) in enumerate(df.iterrows()):
        if position == song_position:
            continue

        identity = _track_identity(
            candidate["track_name"], candidate["artists"]
        )

        # Exclude the selected recording even if it has another track ID.
        if identity == selected_identity:
            continue

        candidate_genres = (
            _genre_tokens(candidate[genre_column]) if genre_column else set()
        )

        if selected_genres and candidate_genres:
            intersection = selected_genres & candidate_genres
            union = selected_genres | candidate_genres
            genre_overlap = len(intersection) / len(union) if union else 0.0
        else:
            genre_overlap = 0.0

        candidates.append({
            "position": position,
            "identity": identity,
            "genre_overlap": genre_overlap,
            "similarity": float(similarity_scores[position]),
        })

    # Sort genre-matching tracks first. Audio similarity breaks ties and
    # ranks candidates within each genre-relevance tier.
    candidates.sort(
        key=lambda item: (
            item["genre_overlap"] > 0,
            item["genre_overlap"],
            item["similarity"],
        ),
        reverse=True,
    )

    # Deduplicate by normalized title + primary artist and apply a soft
    # limit of two recommendations per primary artist.
    recommended_positions = []
    seen_identities = {selected_identity}
    artist_counts = {}
    max_per_artist = 2

    # First pass: prioritize variety, allowing at most two tracks per artist.
    for candidate in candidates:
        position = candidate["position"]
        identity = candidate["identity"]

        if identity in seen_identities:
            continue

        artist_text = df.iloc[position]["artists"]
        if _is_missing_scalar(artist_text):
            primary_artist = ""
        else:
            primary_artist = str(artist_text).split(";")[0].strip()

        normalized_artist = _normalize_track_text(primary_artist)

        if normalized_artist and artist_counts.get(normalized_artist, 0) >= max_per_artist:
            continue

        seen_identities.add(identity)
        recommended_positions.append(position)

        if normalized_artist:
            artist_counts[normalized_artist] = (
                artist_counts.get(normalized_artist, 0) + 1
            )

        if len(recommended_positions) >= top_n:
            break

    # Second pass: if the cap left too few results, relax it rather than
    # returning a short list. Duplicate recordings remain excluded.
    if len(recommended_positions) < top_n:
        already_selected = set(recommended_positions)

        for candidate in candidates:
            position = candidate["position"]
            identity = candidate["identity"]

            if position in already_selected or identity in seen_identities:
                continue

            seen_identities.add(identity)
            recommended_positions.append(position)
            already_selected.add(position)

            if len(recommended_positions) >= top_n:
                break

    result_columns = ["track_id", "track_name", "artists", "genres"]
    available_columns = [
        column for column in result_columns if column in df.columns
    ]

    # If the processed frame uses track_genre rather than genres, preserve
    # that information in the API result under the expected "genres" name.
    results = df.iloc[recommended_positions][available_columns].copy()
    if "genres" not in results.columns and genre_column == "track_genre":
        results["genres"] = df.iloc[recommended_positions]["track_genre"]

    results["similarity_score"] = similarity_scores[recommended_positions]

    return results.reset_index(drop=True)


# ============================================================
# 2. EXPLAIN RECOMMENDATIONS
# ============================================================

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

        difference = abs(
            selected_value - recommended_value
        )

        if difference <= threshold:
            similarities.append(
                (difference / threshold, description)
            )

    if not similarities:
        return (
            "This recommendation has a similar overall "
            "audio profile to your selected track."
        )

    similarities.sort(key=lambda item: item[0])

    strongest_matches = [
        description
        for _, description in similarities[:3]
    ]

    if len(strongest_matches) == 1:
        explanation = strongest_matches[0]

    elif len(strongest_matches) == 2:
        explanation = (
            f"{strongest_matches[0]} and "
            f"{strongest_matches[1]}"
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


# ============================================================
# 3. MOOD PROFILES
# ============================================================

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


# ============================================================
# 4. MOOD FEATURE WEIGHTS
# ============================================================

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


# ============================================================
# 5. FEATURES USED FOR MOOD RECOMMENDATIONS
# ============================================================

MOOD_FEATURES = [
    "energy",
    "valence",
    "danceability",
    "acousticness",
    "tempo"
]


# ============================================================
# 6. MOOD-BASED RECOMMENDATIONS
# ============================================================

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

    Songs with smaller weighted distances are considered
    closer to the selected mood profile.
    """

    # Validate mood.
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

    # Get the selected mood profile and feature weights.
    profile = MOOD_PROFILES[mood]
    weights = MOOD_WEIGHTS[mood]

    # Transform audio features using the fitted scaler.
    X_scaled = transform_audio_features(
        df,
        scaler,
        tempo_median
    )

    song_features = X_scaled[MOOD_FEATURES].values

    # Create the target mood profile.
    target_df = pd.DataFrame(
        [scaler.mean_],
        columns=AUDIO_FEATURES
    )

    # Replace the corresponding features with mood values.
    for feature, value in profile.items():
        target_df.loc[0, feature] = value

    # Scale the target mood profile.
    target_scaled = scaler.transform(target_df)

    target_scaled = pd.DataFrame(
        target_scaled,
        columns=AUDIO_FEATURES
    )[MOOD_FEATURES].values

    # Convert mood weights into a NumPy array.
    weight_values = np.array(
        [weights[feature] for feature in MOOD_FEATURES]
    )

    # Calculate weighted Euclidean distance.
    differences = song_features - target_scaled

    distances = np.sqrt(
        np.sum(
            weight_values * (differences ** 2),
            axis=1
        )
    )

    # Rank songs by ascending distance.
    ranked_indices = distances.argsort()

    # Apply artist diversity.
    selected_indices = []
    skipped_indices = []
    seen_artists = set()

    for index in ranked_indices:

        artist = {
            name.strip().casefold()
            for name in str(
                df.iloc[index]["artists"]
            ).split(";")
            if name.strip()
        }

        if artist.isdisjoint(seen_artists):

            selected_indices.append(index)
            seen_artists.update(artist)

        else:
            skipped_indices.append(index)

        if len(selected_indices) == top_n:
            break

    # Fill remaining slots if necessary.
    if len(selected_indices) < top_n:

        for index in skipped_indices:

            selected_indices.append(index)

            if len(selected_indices) == top_n:
                break

    # Prepare recommendation results.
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

    # Include mood distance for transparency.
    results["mood_distance"] = distances[selected_indices]

    return results.reset_index(drop=True)
