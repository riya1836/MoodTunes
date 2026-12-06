
from unittest.mock import Mock, patch

import httpx
import pytest

from src import feedback


USER_ID = "test-user-123"
TRACK_ID = "test-track-001"
ACCESS_TOKEN = "test-access-token"


def create_mock_response(data):
    """Create a simulated successful HTTP response."""

    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = data

    return response


def test_save_like_feedback():
    """A like should be saved with feedback value 1."""

    mock_result = [
        {
            "user_id": USER_ID,
            "track_id": TRACK_ID,
            "feedback": 1
        }
    ]

    mock_response = create_mock_response(mock_result)

    with patch.object(
        feedback.client,
        "post",
        return_value=mock_response
    ) as mock_post:

        result = feedback.save_feedback(
            USER_ID,
            TRACK_ID,
            1,
            ACCESS_TOKEN
        )

    mock_post.assert_called_once_with(
        "/rest/v1/feedback",
        params={"on_conflict": "user_id,track_id"},
        json={
            "user_id": USER_ID,
            "track_id": TRACK_ID,
            "feedback": 1
        },
        headers={
            "Authorization": f"Bearer {ACCESS_TOKEN}",
            "Prefer": "resolution=merge-duplicates,return=representation"
        }
    )

    assert result[0]["feedback"] == 1


def test_update_like_to_dislike():
    """A like can be updated to a dislike."""

    mock_result = [
        {
            "user_id": USER_ID,
            "track_id": TRACK_ID,
            "feedback": -1
        }
    ]

    mock_response = create_mock_response(mock_result)

    with patch.object(
        feedback.client,
        "post",
        return_value=mock_response
    ):

        result = feedback.save_feedback(
            USER_ID,
            TRACK_ID,
            -1,
            ACCESS_TOKEN
        )

    assert result[0]["feedback"] == -1


def test_invalid_feedback_value():
    """Only 1 (like) and -1 (dislike) should be accepted."""

    with patch.object(feedback.client, "post") as mock_post:

        with pytest.raises(
            ValueError,
            match="Feedback must be 1"
        ):
            feedback.save_feedback(
                USER_ID,
                TRACK_ID,
                0,
                ACCESS_TOKEN
            )

        mock_post.assert_not_called()


def test_get_user_feedback():
    """User feedback should be retrieved successfully."""

    mock_result = [
        {
            "track_id": TRACK_ID,
            "feedback": 1,
            "created_at": "2026-12-01T10:00:00",
            "updated_at": "2026-12-02T10:00:00"
        }
    ]

    mock_response = create_mock_response(mock_result)

    with patch.object(
        feedback.client,
        "get",
        return_value=mock_response
    ) as mock_get:

        result = feedback.get_user_feedback(
            USER_ID,
            ACCESS_TOKEN
        )

    mock_get.assert_called_once_with(
        "/rest/v1/feedback",
        params={
            "select": "track_id,feedback,created_at,updated_at",
            "user_id": f"eq.{USER_ID}",
            "order": "updated_at.desc"
        },
        headers={
            "Authorization": f"Bearer {ACCESS_TOKEN}"
        }
    )

    assert len(result) == 1
    assert result[0]["track_id"] == TRACK_ID
    assert result[0]["feedback"] == 1


def test_delete_feedback():
    """Feedback should be deleted for the specified track."""

    mock_result = [
        {
            "user_id": USER_ID,
            "track_id": TRACK_ID,
            "feedback": 1
        }
    ]

    mock_response = create_mock_response(mock_result)

    with patch.object(
        feedback.client,
        "delete",
        return_value=mock_response
    ) as mock_delete:

        result = feedback.delete_feedback(
            USER_ID,
            TRACK_ID,
            ACCESS_TOKEN
        )

    mock_delete.assert_called_once_with(
        "/rest/v1/feedback",
        params={
            "user_id": f"eq.{USER_ID}",
            "track_id": f"eq.{TRACK_ID}"
        },
        headers={
            "Authorization": f"Bearer {ACCESS_TOKEN}",
            "Prefer": "return=representation"
        }
    )

    assert result[0]["track_id"] == TRACK_ID


def test_save_feedback_http_error():
    """HTTP errors during feedback saving should propagate."""

    request = httpx.Request(
        "POST",
        "https://example.com/rest/v1/feedback"
    )

    response = httpx.Response(
        500,
        request=request
    )

    mock_response = Mock()

    mock_response.raise_for_status.side_effect = (
        httpx.HTTPStatusError(
            "Server error",
            request=request,
            response=response
        )
    )

    with patch.object(
        feedback.client,
        "post",
        return_value=mock_response
    ):

        with pytest.raises(httpx.HTTPStatusError):
            feedback.save_feedback(
                USER_ID,
                TRACK_ID,
                1,
                ACCESS_TOKEN
            )
