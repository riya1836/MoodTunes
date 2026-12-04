
from src.database import client


MIN_LISTEN_SECONDS = 20


def save_listening_event(
    user_id,
    track_id,
    track_name,
    artist_name,
    listened_seconds,
    access_token
):
    """
    Save a qualifying listening event for a user.

    A listening event is saved only when the track
    has been played for at least 20 seconds.
    """

    if not user_id:
        raise ValueError("User ID is required.")

    if not track_id:
        raise ValueError("Track ID is required.")

    if listened_seconds < MIN_LISTEN_SECONDS:
        raise ValueError(
            f"Listening duration must be at least {MIN_LISTEN_SECONDS} seconds."
        )

    response = client.post(
        "/rest/v1/listening_history",
        json={
            "user_id": user_id,
            "track_id": str(track_id),
            "track_name": track_name,
            "artist_name": artist_name,
            "listened_seconds": int(listened_seconds)
        },
        headers={
            "Authorization": f"Bearer {access_token}",
            "Prefer": "return=representation"
        }
    )

    response.raise_for_status()

    return response.json()


def get_user_listening_history(
    user_id,
    access_token,
    limit=100
):
    """
    Retrieve a user's recent listening history.
    Most recent listening events are returned first.
    """

    if not user_id:
        raise ValueError("User ID is required.")

    response = client.get(
        "/rest/v1/listening_history",
        params={
            "select": (
                "id,track_id,track_name,artist_name,"
                "listened_seconds,played_at"
            ),
            "user_id": f"eq.{user_id}",
            "order": "played_at.desc",
            "limit": limit
        },
        headers={
            "Authorization": f"Bearer {access_token}"
        }
    )

    response.raise_for_status()

    return response.json()


def delete_listening_history(
    user_id,
    access_token
):
    """
    Delete all listening history belonging to a user.
    """

    if not user_id:
        raise ValueError("User ID is required.")

    response = client.delete(
        "/rest/v1/listening_history",
        params={
            "user_id": f"eq.{user_id}"
        },
        headers={
            "Authorization": f"Bearer {access_token}",
            "Prefer": "return=representation"
        }
    )

    response.raise_for_status()

    return response.json()
