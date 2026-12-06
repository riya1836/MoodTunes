
from unittest.mock import Mock, patch

import httpx
import pytest

from src import auth


def create_mock_response(data):
    """Create a simulated successful HTTP response."""

    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = data

    return response


def test_register_user_success():
    """Registration should return user details successfully."""

    mock_result = {
        "user": {"id": "test-user-123"},
        "session": None
    }

    mock_response = create_mock_response(mock_result)

    with patch.object(
        auth.client,
        "post",
        return_value=mock_response
    ) as mock_post:

        result = auth.register_user(
            "test@example.com",
            "TestPassword123!"
        )

    mock_post.assert_called_once_with(
        "/auth/v1/signup",
        json={
            "email": "test@example.com",
            "password": "TestPassword123!"
        }
    )

    assert result["user"]["id"] == "test-user-123"
    assert result["session"] is None


def test_register_user_with_session():
    """Registration should handle an active session."""

    mock_result = {
        "user": {"id": "test-user-123"},
        "session": {
            "access_token": "test-access-token"
        }
    }

    mock_response = create_mock_response(mock_result)

    with patch.object(
        auth.client,
        "post",
        return_value=mock_response
    ):

        result = auth.register_user(
            "test@example.com",
            "TestPassword123!"
        )

    assert result["session"]["access_token"] == "test-access-token"


def test_login_user_success():
    """Login should return user details and an access token."""

    mock_result = {
        "user": {"id": "test-user-123"},
        "access_token": "test-access-token"
    }

    mock_response = create_mock_response(mock_result)

    with patch.object(
        auth.client,
        "post",
        return_value=mock_response
    ) as mock_post:

        result = auth.login_user(
            "test@example.com",
            "TestPassword123!"
        )

    mock_post.assert_called_once_with(
        "/auth/v1/token?grant_type=password",
        json={
            "email": "test@example.com",
            "password": "TestPassword123!"
        }
    )

    assert result["user"]["id"] == "test-user-123"
    assert result["access_token"] == "test-access-token"


def test_login_user_failure():
    """Login should propagate HTTP authentication errors."""

    request = httpx.Request(
        "POST",
        "https://example.com/auth/v1/token"
    )

    response = httpx.Response(
        400,
        request=request
    )

    mock_response = Mock()

    mock_response.raise_for_status.side_effect = (
        httpx.HTTPStatusError(
            "Invalid credentials",
            request=request,
            response=response
        )
    )

    with patch.object(
        auth.client,
        "post",
        return_value=mock_response
    ):

        with pytest.raises(httpx.HTTPStatusError):
            auth.login_user(
                "test@example.com",
                "WrongPassword123!"
            )
