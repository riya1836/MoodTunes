
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def calculate_preference_scores(
    candidates,
    df,
    X_scaled,
    feedback_records
):
    """
    Calculate preference scores for candidate songs.

    Positive scores indicate stronger similarity to
    liked songs than disliked songs.
    """

    if candidates.empty:
        return candidates.copy()

    # Separate liked and disliked track IDs
    liked_ids = {
        record["track_id"]
        for record in feedback_records
        if record["feedback"] == 1
    }

    disliked_ids = {
        record["track_id"]
        for record in feedback_records
        if record["feedback"] == -1
    }

    # Find dataset positions of feedback tracks
    track_positions = {
        track_id: index
        for index, track_id in enumerate(df["track_id"])
    }

    liked_indices = [
        track_positions[track_id]
        for track_id in liked_ids
        if track_id in track_positions
    ]

    disliked_indices = [
        track_positions[track_id]
        for track_id in disliked_ids
        if track_id in track_positions
    ]

    # Get candidate positions
    candidate_indices = [
        track_positions.get(track_id)
        for track_id in candidates["track_id"]
    ]

    if any(index is None for index in candidate_indices):
        raise ValueError(
            "One or more candidate tracks are missing from the dataset."
        )

    # Calculate similarity to liked songs
    if liked_indices:
        liked_similarity = cosine_similarity(
            X_scaled.iloc[candidate_indices],
            X_scaled.iloc[liked_indices]
        )
        liked_scores = liked_similarity.mean(axis=1)
    else:
        liked_scores = np.zeros(len(candidates))

    # Calculate similarity to disliked songs
    if disliked_indices:
        disliked_similarity = cosine_similarity(
            X_scaled.iloc[candidate_indices],
            X_scaled.iloc[disliked_indices]
        )
        disliked_scores = disliked_similarity.mean(axis=1)
    else:
        disliked_scores = np.zeros(len(candidates))

    # Preference = similarity to liked - similarity to disliked
    preference_scores = liked_scores - disliked_scores

    results = candidates.copy()
    results["preference_score"] = preference_scores

    return results


def apply_artist_diversity(recommendations, top_n):
    """
    Reduce repeated artists in the recommendation list.

    First pass selects tracks with unique artists.
    Second pass fills remaining slots if necessary.
    """

    if recommendations.empty:
        return recommendations.copy()

    if "artists" not in recommendations.columns:
        return recommendations.head(top_n).reset_index(drop=True)

    selected_indices = []
    skipped_indices = []
    seen_artists = set()

    # First pass: prefer tracks with new artists
    for index, row in recommendations.iterrows():

        artists = str(row["artists"]).split(";")

        artist_set = {
            artist.strip().casefold()
            for artist in artists
            if artist.strip()
        }

        if not artist_set.intersection(seen_artists):
            selected_indices.append(index)
            seen_artists.update(artist_set)
        else:
            skipped_indices.append(index)

        if len(selected_indices) == top_n:
            break

    # Second pass: fill remaining slots if needed
    remaining_slots = top_n - len(selected_indices)

    selected_indices.extend(
        skipped_indices[:remaining_slots]
    )

    return recommendations.loc[selected_indices].reset_index(drop=True)


def personalize_recommendations(
    candidates,
    df,
    X_scaled,
    feedback_records,
    score_column="mood_distance",
    top_n=10,
    min_feedback=3,
    preference_weight=0.30
):
    """
    Rerank recommendations using user feedback.

    Lower original scores are treated as better.
    Higher final scores indicate better recommendations.
    """

    # Validate inputs
    if not 0 <= preference_weight <= 1:
        raise ValueError(
            "preference_weight must be between 0 and 1."
        )

    if top_n <= 0:
        raise ValueError("top_n must be greater than zero.")

    if min_feedback < 0:
        raise ValueError("min_feedback cannot be negative.")

    if score_column not in candidates.columns:
        raise ValueError(
            f"Missing score column: {score_column}"
        )

    if candidates.empty:
        return candidates.copy()

    # Exclude tracks already rated by the user
    rated_track_ids = {
        record["track_id"]
        for record in feedback_records
    }

    unrated_candidates = candidates[
        ~candidates["track_id"].isin(rated_track_ids)
    ].copy()

    if unrated_candidates.empty:
        return unrated_candidates

    # Fallback to baseline if feedback is insufficient
    if len(feedback_records) < min_feedback:
        return apply_artist_diversity(
            unrated_candidates.head(top_n),
            top_n
        )

    # Calculate feedback preference scores
    scored = calculate_preference_scores(
        unrated_candidates,
        df,
        X_scaled,
        feedback_records
    )

    # Convert baseline scores into relevance scores
    # Lower mood distance means better relevance
    baseline_scores = scored[score_column].astype(float)

    baseline_range = (
        baseline_scores.max() - baseline_scores.min()
    )

    if baseline_range == 0:
        baseline_relevance = pd.Series(
            0.5,
            index=scored.index
        )
    else:
        baseline_relevance = (
            1 - (
                (baseline_scores - baseline_scores.min())
                / baseline_range
            )
        )

    # Normalize preference scores
    preference_scores = scored["preference_score"]

    preference_range = (
        preference_scores.max() - preference_scores.min()
    )

    if preference_range == 0:
        normalized_preferences = pd.Series(
            0.5,
            index=scored.index
        )
    else:
        normalized_preferences = (
            (preference_scores - preference_scores.min())
            / preference_range
        )

    # Combine baseline relevance and user preferences
    scored["final_score"] = (
        (1 - preference_weight) * baseline_relevance
        + preference_weight * normalized_preferences
    )

    # Sort by final recommendation score
    scored = scored.sort_values(
        "final_score",
        ascending=False
    )

    # Apply artist diversity after personalization
    recommendations = apply_artist_diversity(
        scored,
        top_n
    )

    return recommendations
