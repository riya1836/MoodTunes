
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def get_valid_listening_seconds(record):
    """Safely read and validate a listening duration."""

    try:
        listened_seconds = int(record.get("listened_seconds", 0))
    except (TypeError, ValueError, OverflowError):
        return 0

    return max(0, listened_seconds)


def calculate_preference_scores(
    candidates,
    df,
    X_scaled,
    feedback_records,
    listening_history_records=None
):
    """
    Calculate preference scores using explicit feedback
    and listening behaviour.

    Likes increase similarity preference.
    Dislikes decrease similarity preference.
    Listening duration and repeated plays provide
    additional, weaker positive preference signals.
    """

    X = np.asarray(X_scaled)

    track_positions = {
        str(track_id): index
        for index, track_id in enumerate(df["track_id"])
    }

    liked_weights = {}
    disliked_weights = {}

    # Explicit feedback: strongest preference signals
    for record in feedback_records:
        track_id = record.get("track_id")
        feedback = record.get("feedback")

        if track_id is None:
            continue

        track_id = str(track_id)

        if track_id not in track_positions:
            continue

        if feedback == 1:
            liked_weights[track_id] = 1.0

        elif feedback == -1:
            disliked_weights[track_id] = 1.0

    # Listening history: weaker positive signals
    history_weights = {}

    for record in listening_history_records or []:
        track_id = record.get("track_id")

        if track_id is None:
            continue

        track_id = str(track_id)

        if track_id not in track_positions:
            continue

        # Explicit dislike takes precedence over listening
        if track_id in disliked_weights:
            continue

        listened_seconds = get_valid_listening_seconds(record)

        if listened_seconds < 20:
            continue

        # Longer sessions contribute more, up to a limit
        duration_weight = min(listened_seconds / 120, 1.0)

        history_weights[track_id] = (
            history_weights.get(track_id, 0.0)
            + duration_weight
        )

    # Prevent listening history from overpowering explicit likes
    for track_id in history_weights:
        history_weights[track_id] = min(
            history_weights[track_id],
            1.5
        ) * 0.35

    # Combine explicit likes and listening preferences
    positive_weights = dict(liked_weights)

    for track_id, weight in history_weights.items():
        positive_weights[track_id] = (
            positive_weights.get(track_id, 0.0) + weight
        )

    liked_positions = [
        track_positions[track_id]
        for track_id in positive_weights
    ]

    liked_weight_values = np.array(
        list(positive_weights.values()),
        dtype=float
    )

    disliked_positions = [
        track_positions[track_id]
        for track_id in disliked_weights
    ]

    disliked_weight_values = np.array(
        list(disliked_weights.values()),
        dtype=float
    )

    candidate_positions = [
        track_positions.get(str(track_id))
        for track_id in candidates["track_id"]
    ]

    preference_scores = []

    for position in candidate_positions:

        if position is None:
            preference_scores.append(0.0)
            continue

        candidate_vector = X[position].reshape(1, -1)

        liked_score = 0.0
        disliked_score = 0.0

        if liked_positions:
            similarities = cosine_similarity(
                candidate_vector,
                X[liked_positions]
            ).flatten()

            liked_score = np.average(
                similarities,
                weights=liked_weight_values
            )

        if disliked_positions:
            similarities = cosine_similarity(
                candidate_vector,
                X[disliked_positions]
            ).flatten()

            disliked_score = np.average(
                similarities,
                weights=disliked_weight_values
            )

        preference_scores.append(
            liked_score - disliked_score
        )

    return pd.Series(
        preference_scores,
        index=candidates.index,
        dtype=float
    )


def apply_artist_diversity(recommendations, top_n):
    """
    Prefer recommendations from different artists.
    Fill remaining positions if there are not enough
    unique artists.
    """

    selected = []
    skipped = []
    seen_artists = set()

    for _, row in recommendations.iterrows():

        artist = str(row["artists"]).strip().lower()

        if artist not in seen_artists:
            selected.append(row)
            seen_artists.add(artist)

        else:
            skipped.append(row)

        if len(selected) == top_n:
            break

    if len(selected) < top_n:
        for row in skipped:
            selected.append(row)

            if len(selected) == top_n:
                break

    if not selected:
        return recommendations.head(top_n).copy()

    return pd.DataFrame(selected).reset_index(drop=True)


def personalize_recommendations(
    candidates,
    df,
    X_scaled,
    feedback_records,
    listening_history_records=None,
    score_column="mood_distance",
    top_n=10,
    min_feedback=3,
    preference_weight=0.30
):
    """
    Rerank mood-based recommendations using explicit
    feedback and listening behaviour.

    Lower mood distance indicates a better mood match.
    Higher preference score indicates greater similarity
    to preferred tracks and lower similarity to disliked tracks.
    """

    if not 0 <= preference_weight <= 1:
        raise ValueError(
            "preference_weight must be between 0 and 1."
        )

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    if min_feedback < 0:
        raise ValueError("min_feedback cannot be negative.")

    if score_column not in candidates.columns:
        raise ValueError(
            f"'{score_column}' column not found in candidates."
        )

    if candidates.empty:
        return candidates.copy()

    listening_history_records = listening_history_records or []
    feedback_records = feedback_records or []

    # Identify tracks already rated by the user
    rated_track_ids = {
        str(record["track_id"])
        for record in feedback_records
        if record.get("track_id") is not None
    }

    # Exclude previously rated tracks
    unrated_candidates = candidates[
        ~candidates["track_id"].astype(str).isin(rated_track_ids)
    ].copy()

    if unrated_candidates.empty:
        return unrated_candidates

    # Count unique listening tracks as additional preference evidence
    listened_track_ids = {
        str(record["track_id"])
        for record in listening_history_records
        if (
            record.get("track_id") is not None
            and str(record["track_id"]) not in rated_track_ids
            and get_valid_listening_seconds(record) >= 20
        )
    }

    unique_feedback_tracks = {
        str(record["track_id"])
        for record in feedback_records
        if record.get("track_id") is not None
    }

    preference_evidence = (
        len(unique_feedback_tracks | listened_track_ids)
    )

    # Fall back to mood recommendations when evidence is insufficient
    if preference_evidence < min_feedback:
        return apply_artist_diversity(
            unrated_candidates,
            top_n
        )

    # Calculate preference scores
    unrated_candidates["preference_score"] = (
        calculate_preference_scores(
            candidates=unrated_candidates,
            df=df,
            X_scaled=X_scaled,
            feedback_records=feedback_records,
            listening_history_records=listening_history_records
        )
    )

    # Normalize baseline mood distances
    mood_distances = unrated_candidates[score_column]

    mood_min = mood_distances.min()
    mood_max = mood_distances.max()

    if mood_max == mood_min:
        baseline_relevance = pd.Series(
            1.0,
            index=unrated_candidates.index
        )
    else:
        normalized_distance = (
            (mood_distances - mood_min)
            / (mood_max - mood_min)
        )

        baseline_relevance = 1 - normalized_distance

    # Normalize preference scores
    preferences = unrated_candidates["preference_score"]

    preference_min = preferences.min()
    preference_max = preferences.max()

    if preference_max == preference_min:
        normalized_preferences = pd.Series(
            0.5,
            index=unrated_candidates.index
        )
    else:
        normalized_preferences = (
            (preferences - preference_min)
            / (preference_max - preference_min)
        )

    # Combine mood relevance and user preference
    unrated_candidates["final_score"] = (
        (1 - preference_weight) * baseline_relevance
        + preference_weight * normalized_preferences
    )

    ranked_recommendations = unrated_candidates.sort_values(
        by="final_score",
        ascending=False
    )

    return apply_artist_diversity(
        ranked_recommendations,
        top_n
    ).head(top_n).reset_index(drop=True)
