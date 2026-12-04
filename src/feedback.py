
from src.database import client


def save_feedback(user_id, track_id, feedback, access_token):
    """
    Save or update a user's feedback for a track.

    feedback:
        1  = Like
       -1  = Dislike
    """

    if feedback not in (1, -1):
        raise ValueError("Feedback must be 1 (like) or -1 (dislike).")

    response = client.post(
        "/rest/v1/feedback",
        params={
            "on_conflict": "user_id,track_id"
        },
        json={
            "user_id": user_id,
            "track_id": track_id,
            "feedback": feedback
        },
        headers={
            "Authorization": f"Bearer {access_token}",
            "Prefer": "resolution=merge-duplicates,return=representation"
        }
    )

    response.raise_for_status()
    return response.json()


def get_user_feedback(user_id, access_token):
    """
    Retrieve all feedback submitted by a user.
    """

    response = client.get(
        "/rest/v1/feedback",
        params={
            "select": "track_id,feedback,created_at,updated_at",
            "user_id": f"eq.{user_id}",
            "order": "updated_at.desc"
        },
        headers={
            "Authorization": f"Bearer {access_token}"
        }
    )

    response.raise_for_status()
    return response.json()


def delete_feedback(user_id, track_id, access_token):
    """
    Remove a user's feedback for a specific track.
    """

    response = client.delete(
        "/rest/v1/feedback",
        params={
            "user_id": f"eq.{user_id}",
            "track_id": f"eq.{track_id}"
        },
        headers={
            "Authorization": f"Bearer {access_token}",
            "Prefer": "return=representation"
        }
    )

    response.raise_for_status()
    return response.json()
