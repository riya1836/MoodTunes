
import pandas as pd

from src.personalization import (
    personalize_recommendations,
    apply_artist_diversity
)
from src.feature_engineering import AUDIO_FEATURES


def create_test_data():
    """Create synthetic track data and standardized audio features."""

    df = pd.DataFrame({
        "track_id": [
            "liked_1",
            "liked_2",
            "disliked_1",
            "candidate_A",
            "candidate_B"
        ],
        "artists": [
            "Artist X",
            "Artist X",
            "Artist Y",
            "Artist A",
            "Artist B"
        ]
    })

    X_scaled = pd.DataFrame(
        [
            [1] * 9,       # Liked song 1
            [0.9] * 9,     # Liked song 2
            [-1] * 9,      # Disliked song
            [0.95] * 9,    # Candidate A: similar to liked songs
            [-0.95] * 9    # Candidate B: similar to disliked song
        ],
        columns=AUDIO_FEATURES
    )

    candidates = pd.DataFrame({
        "track_id": ["candidate_B", "candidate_A"],
        "track_name": ["Candidate B", "Candidate A"],
        "artists": ["Artist B", "Artist A"],
        "mood_distance": [0.1, 0.8]
    })

    feedback_records = [
        {"track_id": "liked_1", "feedback": 1},
        {"track_id": "liked_2", "feedback": 1},
        {"track_id": "disliked_1", "feedback": -1}
    ]

    return df, X_scaled, candidates, feedback_records


def test_personalization_reranks_recommendations():
    """Candidate A should rank first based on positive feedback."""

    df, X_scaled, candidates, feedback_records = create_test_data()

    results = personalize_recommendations(
        candidates=candidates,
        df=df,
        X_scaled=X_scaled,
        feedback_records=feedback_records,
        preference_weight=0.8
    )

    assert not results.empty
    assert results.iloc[0]["track_id"] == "candidate_A"
    assert "preference_score" in results.columns
    assert "final_score" in results.columns


def test_insufficient_feedback_preserves_baseline():
    """Baseline ranking should remain unchanged with insufficient feedback."""

    df, X_scaled, candidates, feedback_records = create_test_data()

    fallback = personalize_recommendations(
        candidates=candidates,
        df=df,
        X_scaled=X_scaled,
        feedback_records=feedback_records[:2],
        min_feedback=3
    )

    assert fallback["track_id"].tolist() == [
        "candidate_B",
        "candidate_A"
    ]

    assert "final_score" not in fallback.columns


def test_previously_rated_tracks_are_excluded():
    """Tracks already rated by the user should not be recommended again."""

    df, X_scaled, candidates, feedback_records = create_test_data()

    rated_candidates = pd.concat(
        [
            candidates,
            pd.DataFrame({
                "track_id": ["liked_1"],
                "track_name": ["Previously liked song"],
                "artists": ["Artist X"],
                "mood_distance": [0.05]
            })
        ],
        ignore_index=True
    )

    filtered_results = personalize_recommendations(
        candidates=rated_candidates,
        df=df,
        X_scaled=X_scaled,
        feedback_records=feedback_records,
        min_feedback=3
    )

    assert "liked_1" not in filtered_results["track_id"].tolist()


def test_artist_diversity():
    """Artist diversity should limit repeated artists in recommendations."""

    artist_candidates = pd.DataFrame({
        "track_id": [
            "song_1",
            "song_2",
            "song_3",
            "song_4"
        ],
        "artists": [
            "Artist X",
            "Artist X",
            "Artist Y",
            "Artist Z"
        ],
        "final_score": [0.95, 0.90, 0.85, 0.80]
    })

    diverse_results = apply_artist_diversity(
        artist_candidates,
        top_n=3
    )

    assert diverse_results["track_id"].tolist() == [
        "song_1",
        "song_3",
        "song_4"
    ]
