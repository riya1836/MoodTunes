
from src.database import client


def _get_headers(access_token):
    """Return headers for an authenticated Supabase request."""
    if not access_token:
        raise ValueError("Authentication token is required.")

    return {
        "Authorization": f"Bearer {access_token}"
    }


def _check_response(response):
    """Raise an error if a Supabase request fails."""
    response.raise_for_status()
    return response.json() if response.content else None


# =========================================
# SAVED TRACKS
# =========================================

def save_track(user_id, track_id, access_token):
    """Save a track to the user's library."""

    response = client.post(
        "/rest/v1/saved_tracks",
        headers={
            **_get_headers(access_token),
            "Prefer": "resolution=ignore-duplicates,return=representation"
        },
        json={
            "user_id": user_id,
            "track_id": str(track_id)
        },
        params={"on_conflict": "user_id,track_id"}
    )

    return _check_response(response)


def remove_saved_track(user_id, track_id, access_token):
    """Remove a saved track."""

    response = client.delete(
        "/rest/v1/saved_tracks",
        headers=_get_headers(access_token),
        params={
            "user_id": f"eq.{user_id}",
            "track_id": f"eq.{track_id}"
        }
    )

    return _check_response(response)


def get_saved_tracks(user_id, access_token):
    """Fetch all tracks saved by a user."""

    response = client.get(
        "/rest/v1/saved_tracks",
        headers=_get_headers(access_token),
        params={
            "select": "*",
            "user_id": f"eq.{user_id}",
            "order": "created_at.desc"
        }
    )

    return _check_response(response) or []


# =========================================
# PLAYLISTS
# =========================================

def create_playlist(user_id, name, access_token, description=None):
    """Create a new playlist."""

    name = name.strip() if isinstance(name, str) else ""

    if not name:
        raise ValueError("Playlist name cannot be empty.")

    response = client.post(
        "/rest/v1/playlists",
        headers={
            **_get_headers(access_token),
            "Prefer": "return=representation"
        },
        json={
            "user_id": user_id,
            "name": name,
            "description": description
        }
    )

    return _check_response(response)


def get_playlists(user_id, access_token):
    """Fetch all playlists belonging to a user."""

    response = client.get(
        "/rest/v1/playlists",
        headers=_get_headers(access_token),
        params={
            "select": "*",
            "user_id": f"eq.{user_id}",
            "order": "position.asc,created_at.desc"
        }
    )

    return _check_response(response) or []


def rename_playlist(user_id, playlist_id, new_name, access_token):
    """Rename an existing playlist."""

    new_name = new_name.strip() if isinstance(new_name, str) else ""

    if not new_name:
        raise ValueError("Playlist name cannot be empty.")

    response = client.patch(
        "/rest/v1/playlists",
        headers={
            **_get_headers(access_token),
            "Prefer": "return=representation"
        },
        params={
            "id": f"eq.{playlist_id}",
            "user_id": f"eq.{user_id}"
        },
        json={
            "name": new_name
        }
    )

    return _check_response(response)


def delete_playlist(user_id, playlist_id, access_token):
    """Delete a playlist and its associated tracks."""

    response = client.delete(
        "/rest/v1/playlists",
        headers=_get_headers(access_token),
        params={
            "id": f"eq.{playlist_id}",
            "user_id": f"eq.{user_id}"
        }
    )

    return _check_response(response)


# =========================================
# PLAYLIST TRACKS
# =========================================

def add_track_to_playlist(
    user_id,
    playlist_id,
    track_id,
    access_token,
    position=0
):
    """Add a track to a playlist."""

    response = client.post(
        "/rest/v1/playlist_tracks",
        headers={
            **_get_headers(access_token),
            "Prefer": "resolution=ignore-duplicates,return=representation"
        },
        params={
            "on_conflict": "playlist_id,track_id"
        },
        json={
            "user_id": user_id,
            "playlist_id": playlist_id,
            "track_id": str(track_id),
            "position": position
        }
    )

    return _check_response(response)


def remove_track_from_playlist(
    user_id,
    playlist_id,
    track_id,
    access_token
):
    """Remove a track from a playlist."""

    response = client.delete(
        "/rest/v1/playlist_tracks",
        headers=_get_headers(access_token),
        params={
            "user_id": f"eq.{user_id}",
            "playlist_id": f"eq.{playlist_id}",
            "track_id": f"eq.{track_id}"
        }
    )

    return _check_response(response)


def get_playlist_tracks(user_id, playlist_id, access_token):
    """Fetch tracks belonging to a particular playlist."""

    response = client.get(
        "/rest/v1/playlist_tracks",
        headers=_get_headers(access_token),
        params={
            "select": "*",
            "user_id": f"eq.{user_id}",
            "playlist_id": f"eq.{playlist_id}",
            "order": "position.asc,added_at.asc"
        }
    )

    return _check_response(response) or []


def reorder_playlist_tracks(user_id, playlist_id, track_ids, access_token):
    """Update the order of tracks in a playlist."""

    if len(track_ids) != len(set(track_ids)):
        raise ValueError("A playlist cannot contain duplicate track IDs.")

    updated_tracks = []

    for position, track_id in enumerate(track_ids):
        response = client.patch(
            "/rest/v1/playlist_tracks",
            headers={
                **_get_headers(access_token),
                "Prefer": "return=representation"
            },
            params={
                "user_id": f"eq.{user_id}",
                "playlist_id": f"eq.{playlist_id}",
                "track_id": f"eq.{track_id}"
            },
            json={
                "position": position
            }
        )

        updated_tracks.extend(_check_response(response) or [])

    return updated_tracks
