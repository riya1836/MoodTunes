
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.feedback import get_user_feedback
from src.library import (
    get_saved_tracks,
    get_playlists,
    get_playlist_tracks,
)


# Initial preference weights.
# These are heuristic starting values, not trained parameters.
LIKE_WEIGHT = 3.0
DISLIKE_WEIGHT = -4.0
SAVE_WEIGHT = 1.5
PLAYLIST_WEIGHT = 1.0


def get_user_interactions(user_id, access_token):
    """
    Retrieve all preference signals for one user.

    Explicit feedback takes priority over implicit library signals.
    A track appearing in multiple playlists is counted only once.
    """

    feedback_records = get_user_feedback(user_id, access_token)
    saved_records = get_saved_tracks(user_id, access_token)
    playlists = get_playlists(user_id, access_token)

    feedback_by_track = {
        str(record["track_id"]): int(record["feedback"])
        for record in feedback_records
        if record.get("track_id") is not None
    }

    saved_track_ids = {
        str(record["track_id"])
        for record in saved_records
        if record.get("track_id") is not None
    }

    playlist_track_ids = set()

    for playlist in playlists:
        playlist_id = playlist.get("id")

        if not playlist_id:
            continue

        tracks = get_playlist_tracks(
            user_id,
            playlist_id,
            access_token
        )

        for record in tracks:
            track_id = record.get("track_id")

            if track_id is not None:
                playlist_track_ids.add(str(track_id))

    # One final weight per distinct track.
    # Explicit likes/dislikes override saved and playlist signals.
    track_weights = {}

    all_track_ids = (
        set(feedback_by_track)
        | saved_track_ids
        | playlist_track_ids
    )

    for track_id in all_track_ids:

        if track_id in feedback_by_track:
            feedback = feedback_by_track[track_id]

            if feedback == 1:
                track_weights[track_id] = LIKE_WEIGHT
            else:
                track_weights[track_id] = DISLIKE_WEIGHT

        elif track_id in saved_track_ids:
            track_weights[track_id] = SAVE_WEIGHT

        else:
            track_weights[track_id] = PLAYLIST_WEIGHT

    return track_weights


def apply_artist_diversity(recommendations, top_n):
    """
    Prefer different artists while filling remaining slots
    when there are not enough unique artists.
    """

    selected = []
    skipped = []
    seen_artists = set()

    for _, row in recommendations.iterrows():

        artists = {
            artist.strip().casefold()
            for artist in str(row.get("artists", "")).split(";")
            if artist.strip()
        }

        if artists.isdisjoint(seen_artists):
            selected.append(row)
            seen_artists.update(artists)
        else:
            skipped.append(row)

        if len(selected) >= top_n:
            break

    if len(selected) < top_n:
        for row in skipped:
            selected.append(row)

            if len(selected) >= top_n:
                break

    if not selected:
        return recommendations.head(top_n).copy()

    return pd.DataFrame(selected).reset_index(drop=True)


def get_made_for_you_recommendations(
    user_id,
    access_token,
    df,
    X_scaled,
    top_n=10,
):
    """
    Generate recommendations using the user's overall music taste.

    Signals:
        Like       = +3.0
        Dislike    = -4.0
        Saved      = +1.5
        Playlist   = +1.0

    Uses cosine similarity between standardized audio features
    and weighted positive/negative preference profiles.
    """

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    if "track_id" not in df.columns:
        raise ValueError("Dataset must contain track_id.")

    if "artists" not in df.columns:
        raise ValueError("Dataset must contain artists.")

    if len(df) != len(X_scaled):
        raise ValueError(
            "Dataset and scaled feature matrix must have equal lengths."
        )

    if df.empty:
        return df.copy()

    # Step 1: Retrieve the user's interactions.
    track_weights = get_user_interactions(
        user_id,
        access_token
    )

    # Step 2: Map catalogue track IDs to feature-matrix positions.
    track_positions = {
        str(track_id): position
        for position, track_id in enumerate(df["track_id"])
        if pd.notna(track_id)
    }

    positive_positions = []
    positive_weights = []

    negative_positions = []
    negative_weights = []

    interacted_positions = set()

    for track_id, weight in track_weights.items():

        position = track_positions.get(track_id)

        if position is None:
            continue

        interacted_positions.add(position)

        if weight > 0:
            positive_positions.append(position)
            positive_weights.append(weight)

        elif weight < 0:
            negative_positions.append(position)
            negative_weights.append(abs(weight))

    # Step 3: Prepare the standardized feature matrix.
    X = np.asarray(X_scaled, dtype=float)

    if not np.isfinite(X).all():
        raise ValueError(
            "Scaled audio features contain invalid values."
        )

    # Step 4: Handle cold-start users.
    # If no interactions match the catalogue, use popularity
    # when available, otherwise return a stable catalogue fallback.
    if not positive_positions and not negative_positions:

        fallback = df.copy()

        if "popularity" in fallback.columns:
            fallback = fallback.sort_values(
                "popularity",
                ascending=False,
                kind="stable"
            )

        fallback = fallback.head(top_n).copy()
        fallback["preference_score"] = 0.0
        fallback["recommendation_basis"] = "discovery"

        return apply_artist_diversity(
            fallback,
            top_n
        )

    # Step 5: Build weighted positive and negative profiles.
    positive_profile = None
    negative_profile = None

    if positive_positions:
        positive_vectors = X[positive_positions]

        positive_profile = np.average(
            positive_vectors,
            axis=0,
            weights=positive_weights
        ).reshape(1, -1)

    if negative_positions:
        negative_vectors = X[negative_positions]

        negative_profile = np.average(
            negative_vectors,
            axis=0,
            weights=negative_weights
        ).reshape(1, -1)

    # Step 6: Exclude tracks the user has already interacted with.
    candidate_positions = [
        position
        for position in range(len(df))
        if position not in interacted_positions
    ]

    if not candidate_positions:
        return df.iloc[0:0].copy()

    candidates = df.iloc[candidate_positions].copy()

    candidate_vectors = X[candidate_positions]

    # Step 7: Calculate preference similarity.
    preference_scores = np.zeros(
        len(candidate_positions),
        dtype=float
    )

    if positive_profile is not None:
        positive_similarity = cosine_similarity(
            candidate_vectors,
            positive_profile
        ).ravel()

        preference_scores += positive_similarity

    if negative_profile is not None:
        negative_similarity = cosine_similarity(
            candidate_vectors,
            negative_profile
        ).ravel()

        preference_scores -= negative_similarity

    candidates["preference_score"] = preference_scores
    candidates["recommendation_basis"] = "taste_profile"

    # Step 8: Rank recommendations.
    candidates = candidates.sort_values(
        "preference_score",
        ascending=False,
        kind="stable"
    )

    # Step 9: Apply artist diversity.
    return apply_artist_diversity(
        candidates,
        top_n
    ).head(top_n).reset_index(drop=True)
