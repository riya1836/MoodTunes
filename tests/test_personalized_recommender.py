
from unittest.mock import patch

import pandas as pd
import pytest

from src import personalized_recommender as recommender


@pytest.fixture
def sample_data():
    """Create a small synthetic dataset for testing."""

    df = pd.DataFrame({
        "track_id": ["track_1", "track_2", "track_3"],
        "track_name": ["Song A", "Song B", "Song C"],
        "artists": ["Artist A", "Artist B", "Artist C"]
    })

    candidates = pd.DataFrame({
        "track_id": ["track_1", "track_2"],
        "track_name": ["Song A", "Song B"],
        "artists": ["Artist A", "Artist B"],
        "mood_distance": [0.2, 0.5]
    })

    personalized_results = pd.DataFrame({
        "track_id": ["track_1", "track_2"],
        "track_name": ["Song A", "Song B"],
        "preference_score": [0.9, 0.5],
        "final_score": [0.85, 0.55]
    })

    feedback_records = [
        {"track_id": "track_1", "feedback": 1},
        {"track_id": "track_2", "feedback": -1}
    ]

    listening_history_records = [
        {
            "track_id": "track_1",
            "listen_seconds": 180,
            "play_count": 3
        }
    ]

    X_scaled = pd.DataFrame({
        "feature_1": [0.1, 0.2, 0.3]
    })

    return {
        "df": df,
        "candidates": candidates,
        "results": personalized_results,
        "feedback": feedback_records,
        "history": listening_history_records,
        "X_scaled": X_scaled
    }


def test_personalized_recommendation_pipeline(sample_data):
    """All recommendation components should be called correctly."""

    data = sample_data

    mock_scaler = object()
    tempo_median = 120.0

    with (
        patch.object(
            recommender,
            "recommend_by_mood",
            return_value=data["candidates"]
        ) as mock_mood,

        patch.object(
            recommender,
            "get_user_feedback",
            return_value=data["feedback"]
        ) as mock_feedback,

        patch.object(
            recommender,
            "get_user_listening_history",
            return_value=data["history"]
        ) as mock_history,

        patch.object(
            recommender,
            "transform_audio_features",
            return_value=data["X_scaled"]
        ) as mock_transform,

        patch.object(
            recommender,
            "personalize_recommendations",
            return_value=data["results"]
        ) as mock_personalize
    ):

        results = recommender.get_personalized_recommendations(
            mood="Happy",
            df=data["df"],
            scaler=mock_scaler,
            tempo_median=tempo_median,
            user_id="test-user-123",
            access_token="test-access-token",
            top_n=10,
            candidate_pool_size=50,
            min_feedback=3,
            preference_weight=0.30
        )

    # Verify baseline mood recommendations.
    mock_mood.assert_called_once_with(
        mood="Happy",
        df=data["df"],
        top_n=50,
        scaler=mock_scaler,
        tempo_median=tempo_median
    )

    # Verify feedback retrieval.
    mock_feedback.assert_called_once_with(
        "test-user-123",
        "test-access-token"
    )

    # Verify listening history retrieval.
    mock_history.assert_called_once_with(
        "test-user-123",
        "test-access-token",
        limit=500
    )

    # Verify audio feature transformation.
    mock_transform.assert_called_once_with(
        data["df"],
        mock_scaler,
        tempo_median
    )

    # Verify personalization receives all required inputs.
    mock_personalize.assert_called_once_with(
        candidates=data["candidates"],
        df=data["df"],
        X_scaled=data["X_scaled"],
        feedback_records=data["feedback"],
        listening_history_records=data["history"],
        score_column="mood_distance",
        top_n=10,
        min_feedback=3,
        preference_weight=0.30
    )

    # Verify final recommendations.
    pd.testing.assert_frame_equal(
        results,
        data["results"]
    )


def test_candidate_pool_smaller_than_top_n(sample_data):
    """Candidate pool must not be smaller than requested recommendations."""

    data = sample_data

    with (
        patch.object(recommender, "recommend_by_mood") as mock_mood,
        patch.object(recommender, "get_user_feedback") as mock_feedback
    ):

        with pytest.raises(
            ValueError,
            match="candidate_pool_size must be at least top_n"
        ):
            recommender.get_personalized_recommendations(
                mood="Happy",
                df=data["df"],
                scaler=None,
                tempo_median=120.0,
                user_id="test-user-123",
                access_token="test-access-token",
                top_n=10,
                candidate_pool_size=5
            )

        # Pipeline should stop before making any external calls.
        mock_mood.assert_not_called()
        mock_feedback.assert_not_called()


def test_empty_feedback_is_passed_to_personalization(sample_data):
    """The pipeline should handle users with no explicit feedback."""

    data = sample_data

    empty_feedback = []

    with (
        patch.object(
            recommender,
            "recommend_by_mood",
            return_value=data["candidates"]
        ),

        patch.object(
            recommender,
            "get_user_feedback",
            return_value=empty_feedback
        ),

        patch.object(
            recommender,
            "get_user_listening_history",
            return_value=[]
        ),

        patch.object(
            recommender,
            "transform_audio_features",
            return_value=data["X_scaled"]
        ),

        patch.object(
            recommender,
            "personalize_recommendations",
            return_value=data["candidates"]
        ) as mock_personalize
    ):

        results = recommender.get_personalized_recommendations(
            mood="Calm",
            df=data["df"],
            scaler=None,
            tempo_median=120.0,
            user_id="new-user-123",
            access_token="test-access-token"
        )

    assert not results.empty

    assert mock_personalize.call_args.kwargs[
        "feedback_records"
    ] == []

    assert mock_personalize.call_args.kwargs[
        "listening_history_records"
    ] == []


def test_feedback_retrieval_error_is_propagated(sample_data):
    """Feedback retrieval errors should not be silently ignored."""

    data = sample_data

    with (
        patch.object(
            recommender,
            "recommend_by_mood",
            return_value=data["candidates"]
        ),

        patch.object(
            recommender,
            "get_user_feedback",
            side_effect=RuntimeError("Feedback service unavailable")
        )
    ):

        with pytest.raises(
            RuntimeError,
            match="Feedback service unavailable"
        ):
            recommender.get_personalized_recommendations(
                mood="Happy",
                df=data["df"],
                scaler=None,
                tempo_median=120.0,
                user_id="test-user-123",
                access_token="test-access-token"
            )
