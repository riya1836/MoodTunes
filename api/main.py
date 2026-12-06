
from contextlib import asynccontextmanager
from pathlib import Path
import json
import os
from typing import Literal

import httpx
from fastapi import (
    FastAPI,
    HTTPException,
    Depends,
    Query,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field

from src.data_preprocessing import load_and_prepare_tracks
from src.clustering import load_pipeline_artifacts
from src.feature_engineering import transform_audio_features

from src.recommendation_engine import (
    recommend_by_mood,
    recommend_similar_songs,
    explain_recommendation,
)

from src.auth import (
    register_user,
    login_user,
    update_user_password,
    delete_user_account,
)

from src.feedback import (
    save_feedback,
    get_user_feedback,
    delete_feedback,
)

from src.personalized_recommender import get_personalized_recommendations
from src.made_for_you_recommender import get_made_for_you_recommendations
from src.database import client
from src.listening_history import (
    save_listening_event,
    get_user_listening_history,
    delete_listening_history,
)
from src.library import (
    save_track,
    remove_saved_track,
    get_saved_tracks,
    create_playlist,
    get_playlists,
    rename_playlist,
    delete_playlist,
    add_track_to_playlist,
    remove_track_from_playlist,
    get_playlist_tracks,
    reorder_playlist_tracks,
)


# --------------------------------------------------
# Authentication scheme
# --------------------------------------------------

security = HTTPBearer()


# --------------------------------------------------
# Project paths and startup
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading MoodTunes recommendation system...")

    dataset_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "spotify_tracks_cleaned.csv"
    )

    models_path = PROJECT_ROOT / "models"

    df = load_and_prepare_tracks(dataset_path)

    kmeans, scaler, config = load_pipeline_artifacts(models_path)

    tempo_median = config["tempo_median"]

    X_scaled = transform_audio_features(
        df,
        scaler,
        tempo_median,
    )

    app.state.df = df
    app.state.kmeans = kmeans
    app.state.scaler = scaler
    app.state.tempo_median = tempo_median
    app.state.X_scaled = X_scaled

    print(
        f"MoodTunes loaded successfully: {len(df)} unique tracks."
    )

    yield

    print("MoodTunes API shutting down.")


app = FastAPI(
    title="MoodTunes API",
    description="Explainable and personalized music recommendation system",
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# CORS
# --------------------------------------------------

cors_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Request models
# --------------------------------------------------

class UserCredentials(BaseModel):
    email: str = Field(min_length=5)
    password: str = Field(min_length=8)


class FeedbackRequest(BaseModel):
    track_id: str = Field(min_length=1)
    feedback: Literal[1, -1]


class TrackRequest(BaseModel):
    track_id: str = Field(min_length=1)


class ListeningHistoryRequest(BaseModel):
    track_id: str = Field(min_length=1, max_length=200)
    track_name: str | None = Field(default=None, max_length=300)
    artist_name: str | None = Field(default=None, max_length=500)
    listened_seconds: int = Field(ge=20, le=3600)


class PlaylistCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str | None = None


class PlaylistRenameRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class PlaylistTrackRequest(BaseModel):
    track_id: str = Field(min_length=1)
    position: int = Field(default=0, ge=0)


class PlaylistReorderRequest(BaseModel):
    track_ids: list[str]


class PasswordUpdateRequest(BaseModel):
    current_password: str = Field(min_length=1)
    new_password: str = Field(min_length=8)


class RefreshTokenRequest(BaseModel):
    refresh_token: str = Field(min_length=1)


# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def dataframe_to_records(dataframe):
    return json.loads(
        dataframe.to_json(orient="records")
    )


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
):
    """
    Validate the Supabase access token and retrieve
    the authenticated user's ID.
    """

    token = credentials.credentials

    try:
        response = client.get(
            "/auth/v1/user",
            headers={
                "Authorization": f"Bearer {token}"
            },
        )

        response.raise_for_status()

        user_data = response.json()

        return {
            "user_id": user_data["id"],
            "access_token": token,
        }

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired access token.",
        )

    except (KeyError, ValueError):
        raise HTTPException(
            status_code=401,
            detail="Unable to verify user.",
        )


# --------------------------------------------------
# General endpoints
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Welcome to MoodTunes API",
        "status": "running",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "tracks_loaded": len(app.state.df),
    }


# --------------------------------------------------
# Authentication endpoints
# --------------------------------------------------

@app.post("/auth/signup")
def signup(credentials: UserCredentials):
    try:
        result = register_user(
            credentials.email,
            credentials.password,
        )

        return {
            "message": "Signup request completed.",
            "data": result,
        }

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=400,
            detail="Signup failed. Check your details or try another email.",
        )


@app.post("/auth/login")
def login(credentials: UserCredentials):
    try:
        return login_user(
            credentials.email,
            credentials.password,
        )

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=401,
            detail="Invalid email or password.",
        )


@app.post("/auth/refresh")
def refresh_auth_session(request: RefreshTokenRequest):
    """
    Exchange a Supabase refresh token for a fresh access token.
    The refresh token is sent by the authenticated frontend session.
    """

    try:
        response = client.post(
            "/auth/v1/token",
            params={"grant_type": "refresh_token"},
            json={"refresh_token": request.refresh_token},
        )

        response.raise_for_status()
        return response.json()

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=401,
            detail="Session refresh failed. Please log in again.",
        )

    except httpx.RequestError:
        raise HTTPException(
            status_code=502,
            detail="Could not connect to the authentication service.",
        )


@app.patch("/auth/update-password")
def change_account_password(
    request: PasswordUpdateRequest,
    user: dict = Depends(get_current_user),
):
    try:
        updated_user = update_user_password(
            request.current_password,
            request.new_password,
            user["access_token"],
        )

        return {
            "message": "Password updated successfully.",
            "user": updated_user,
        }

    except httpx.HTTPStatusError as exc:
        error_detail = "Unable to update password. Check your current password and try again."

        try:
            supabase_error = exc.response.json()
            error_detail = (
                supabase_error.get("msg")
                or supabase_error.get("message")
                or supabase_error.get("error_description")
                or error_detail
            )
        except (ValueError, AttributeError):
            pass

        raise HTTPException(
            status_code=400,
            detail=error_detail,
        )


@app.delete("/auth/delete-account")
def remove_account(user: dict = Depends(get_current_user)):
    try:
        delete_user_account(
            user["user_id"],
            user["access_token"],
        )

        return {
            "message": "Your MoodTunes account has been permanently deleted."
        }

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=502,
            detail="Account deletion failed. Please try again later.",
        )


# --------------------------------------------------
# Mood-based recommendations
# --------------------------------------------------

@app.get("/recommendations/mood/{mood}")
def mood_recommendations(
    mood: str,
    top_n: int = Query(default=10, ge=1, le=50),
):
    try:
        recommendations = recommend_by_mood(
            mood=mood,
            df=app.state.df,
            top_n=top_n,
            scaler=app.state.scaler,
            tempo_median=app.state.tempo_median,
        )

        return {
            "mood": mood,
            "recommendations": dataframe_to_records(
                recommendations
            ),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )


# --------------------------------------------------
# Track search
# --------------------------------------------------

@app.get("/tracks/search")
def search_tracks(
    q: str = Query(min_length=1, max_length=120),
    artist: str | None = Query(default=None, max_length=120),
    limit: int = Query(default=20, ge=1, le=50),
):
    """
    Search the local Spotify catalogue by track title OR artist.

    Supports:
    - song-title searches (e.g. "Anti-Hero")
    - artist searches (e.g. "Taylor Swift")
    - combined searches (e.g. "Taylor Swift Anti-Hero")
    """

    query = q.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Search query cannot be empty.",
        )

    tracks = app.state.df.copy()

    # Normalise searchable fields so missing values never break matching.
    title = tracks["track_name"].fillna("").astype(str)
    artists = tracks["artists"].fillna("").astype(str)

    query_lower = query.casefold()
    title_lower = title.str.casefold()
    artists_lower = artists.str.casefold()

    # Search both fields. For multi-word queries, require every query token
    # to appear somewhere in the combined title + artist text.
    query_tokens = [token for token in query_lower.split() if token]
    combined_lower = title_lower + " " + artists_lower

    token_match = combined_lower.apply(
        lambda value: all(token in value for token in query_tokens)
    )

    title_contains = title_lower.str.contains(
        query_lower,
        regex=False,
        na=False,
    )

    artist_contains = artists_lower.str.contains(
        query_lower,
        regex=False,
        na=False,
    )

    matches = tracks[token_match | title_contains | artist_contains].copy()

    # Keep the optional artist filter as an additional narrowing condition.
    if artist and artist.strip():
        matches = matches[
            matches["artists"].fillna("").astype(str).str.contains(
                artist.strip(),
                case=False,
                regex=False,
                na=False,
            )
        ]

    if matches.empty:
        return {
            "query": query,
            "results": [],
        }

    matched_title = matches["track_name"].fillna("").astype(str)
    matched_artists = matches["artists"].fillna("").astype(str)

    # Rank exact title matches first, then title prefixes, then exact artist
    # matches and artist prefixes. General title/artist matches follow.
    matches["_exact_title"] = (
        matched_title.str.casefold() == query_lower
    )

    matches["_title_starts"] = (
        matched_title.str.casefold().str.startswith(query_lower)
    )

    matches["_exact_artist"] = (
        matched_artists.str.casefold() == query_lower
    )

    matches["_artist_starts"] = (
        matched_artists.str.casefold().str.startswith(query_lower)
    )

    matches["_title_contains"] = (
        matched_title.str.casefold().str.contains(
            query_lower,
            regex=False,
            na=False,
        )
    )

    sort_columns = [
        "_exact_title",
        "_title_starts",
        "_exact_artist",
        "_artist_starts",
        "_title_contains",
    ]

    ascending = [False] * len(sort_columns)

    if "popularity" in matches.columns:
        sort_columns.append("popularity")
        ascending.append(False)

    matches = matches.sort_values(
        sort_columns,
        ascending=ascending,
        kind="stable",
    )

    results = matches.drop(
        columns=[
            "_exact_title",
            "_title_starts",
            "_exact_artist",
            "_artist_starts",
            "_title_contains",
        ],
        errors="ignore",
    ).head(limit)

    return {
        "query": query,
        "results": dataframe_to_records(results),
    }


# --------------------------------------------------
# Similar-song recommendations
# --------------------------------------------------

@app.get("/recommendations/similar")
def similar_recommendations(
    track_name: str,
    artist_name: str,
    top_n: int = Query(default=10, ge=1, le=50),
):
    try:
        recommendations = recommend_similar_songs(
            track_name=track_name,
            artist_name=artist_name,
            df=app.state.df,
            X_scaled=app.state.X_scaled,
            top_n=top_n,
        )

        selected_matches = app.state.df[
            (
                app.state.df["track_name"].str.lower()
                == track_name.lower()
            )
            &
            (
                app.state.df["artists"]
                .str.lower()
                .str.contains(
                    artist_name.lower(),
                    regex=False,
                )
            )
        ]

        if len(selected_matches) != 1:
            raise ValueError(
                "Could not uniquely identify the selected song."
            )

        selected_track = selected_matches.iloc[0]

        results = []

        for record in recommendations.to_dict(
            orient="records"
        ):
            matching_track = app.state.df[
                app.state.df["track_id"]
                == record["track_id"]
            ]

            if matching_track.empty:
                continue

            recommended_track = matching_track.iloc[0]

            record["explanation"] = explain_recommendation(
                selected_track,
                recommended_track,
            )

            results.append(record)

        return {
            "selected_track": {
                "track_name": track_name,
                "artist_name": artist_name,
            },
            "recommendations": results,
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )


# --------------------------------------------------
# Personalized recommendations
# --------------------------------------------------

@app.get("/recommendations/personalized/{mood}")
def personalized_recommendations(
    mood: str,
    top_n: int = Query(default=10, ge=1, le=50),
    user: dict = Depends(get_current_user),
):
    try:
        recommendations = get_personalized_recommendations(
            mood=mood,
            df=app.state.df,
            scaler=app.state.scaler,
            tempo_median=app.state.tempo_median,
            user_id=user["user_id"],
            access_token=user["access_token"],
            top_n=top_n,
        )

        records = dataframe_to_records(recommendations)

        return {
            "mood": mood,
            "recommendations": records,
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=502,
            detail="Could not retrieve personalization data.",
        )


@app.get("/recommendations/made-for-you")
def made_for_you_recommendations(
    top_n: int = Query(default=10, ge=1, le=50),
    user: dict = Depends(get_current_user),
):
    try:
        recommendations = get_made_for_you_recommendations(
            user_id=user["user_id"],
            access_token=user["access_token"],
            df=app.state.df,
            X_scaled=app.state.X_scaled,
            top_n=top_n,
        )

        return {
            "recommendations": dataframe_to_records(recommendations),
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=502,
            detail="Could not retrieve your personalization data.",
        )

    except httpx.RequestError:
        raise HTTPException(
            status_code=502,
            detail="Could not connect to the personalization service.",
        )


# --------------------------------------------------
# Feedback endpoints
# --------------------------------------------------

@app.post("/feedback")
def submit_feedback(
    request: FeedbackRequest,
    user: dict = Depends(get_current_user),
):
    try:
        result = save_feedback(
            user_id=user["user_id"],
            track_id=request.track_id,
            feedback=request.feedback,
            access_token=user["access_token"],
        )

        return {
            "message": "Feedback saved successfully.",
            "data": result,
        }

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=400,
            detail="Unable to save feedback.",
        )


@app.get("/feedback")
def fetch_feedback(
    user: dict = Depends(get_current_user),
):
    try:
        result = get_user_feedback(
            user_id=user["user_id"],
            access_token=user["access_token"],
        )

        return {
            "feedback": result
        }

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=502,
            detail="Unable to retrieve feedback.",
        )


@app.delete("/feedback/{track_id}")
def remove_feedback(
    track_id: str,
    user: dict = Depends(get_current_user),
):
    try:
        result = delete_feedback(
            user_id=user["user_id"],
            track_id=track_id,
            access_token=user["access_token"],
        )

        return {
            "message": "Feedback deleted successfully.",
            "data": result,
        }

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=400,
            detail="Unable to delete feedback.",
        )


# --------------------------------------------------
# Saved tracks endpoints
# --------------------------------------------------

@app.post("/library/saved")
def save_library_track(
    request: TrackRequest,
    user: dict = Depends(get_current_user),
):
    try:
        result = save_track(
            user["user_id"],
            request.track_id,
            user["access_token"],
        )

        return {
            "message": "Track saved successfully.",
            "data": result,
        }

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=400,
            detail="Unable to save track.",
        )


@app.get("/library/saved")
def fetch_saved_tracks(user: dict = Depends(get_current_user)):
    try:
        result = get_saved_tracks(user["user_id"], user["access_token"])
        return {"saved_tracks": result}

    except httpx.HTTPStatusError as exc:
        # Diagnostic details are printed only in the backend terminal.
        # Do not print request headers or access tokens.
        print(
            "Supabase saved_tracks request failed:",
            "status =", exc.response.status_code,
            "response =", exc.response.text[:1000],
        )

        raise HTTPException(
            status_code=502,
            detail="Unable to retrieve saved tracks. Check backend terminal for Supabase error.",
        )

    except httpx.RequestError as exc:
        print("Supabase saved_tracks connection error:", repr(exc))

        raise HTTPException(
            status_code=502,
            detail="Could not connect to Supabase while retrieving saved tracks.",
        )


@app.delete("/library/saved/{track_id}")
def unsave_library_track(
    track_id: str,
    user: dict = Depends(get_current_user),
):
    try:
        remove_saved_track(
            user["user_id"],
            track_id,
            user["access_token"],
        )

        return {"message": "Track removed from saved tracks."}

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=400,
            detail="Unable to remove saved track.",
        )


# --------------------------------------------------
# Playlist endpoints
# --------------------------------------------------

@app.post("/library/playlists")
def add_playlist(
    request: PlaylistCreateRequest,
    user: dict = Depends(get_current_user),
):
    try:
        result = create_playlist(
            user["user_id"],
            request.name,
            user["access_token"],
            request.description,
        )

        return {
            "message": "Playlist created successfully.",
            "data": result,
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=400,
            detail="Unable to create playlist.",
        )


@app.get("/library/playlists")
def fetch_playlists(user: dict = Depends(get_current_user)):
    try:
        result = get_playlists(user["user_id"], user["access_token"])
        return {"playlists": result}

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=502,
            detail="Unable to retrieve playlists.",
        )


@app.patch("/library/playlists/{playlist_id}")
def update_playlist(
    playlist_id: str,
    request: PlaylistRenameRequest,
    user: dict = Depends(get_current_user),
):
    try:
        result = rename_playlist(
            user["user_id"],
            playlist_id,
            request.name,
            user["access_token"],
        )

        return {
            "message": "Playlist renamed successfully.",
            "data": result,
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=400,
            detail="Unable to rename playlist.",
        )


@app.delete("/library/playlists/{playlist_id}")
def remove_playlist(
    playlist_id: str,
    user: dict = Depends(get_current_user),
):
    try:
        delete_playlist(
            user["user_id"],
            playlist_id,
            user["access_token"],
        )

        return {"message": "Playlist deleted successfully."}

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=400,
            detail="Unable to delete playlist.",
        )


# --------------------------------------------------
# Playlist track endpoints
# --------------------------------------------------

@app.post("/library/playlists/{playlist_id}/tracks")
def add_playlist_track(
    playlist_id: str,
    request: PlaylistTrackRequest,
    user: dict = Depends(get_current_user),
):
    try:
        result = add_track_to_playlist(
            user["user_id"],
            playlist_id,
            request.track_id,
            user["access_token"],
            request.position,
        )

        return {
            "message": "Track added to playlist.",
            "data": result,
        }

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=400,
            detail="Unable to add track to playlist.",
        )


@app.get("/library/playlists/{playlist_id}/tracks")
def fetch_playlist_tracks(
    playlist_id: str,
    user: dict = Depends(get_current_user),
):
    try:
        result = get_playlist_tracks(
            user["user_id"],
            playlist_id,
            user["access_token"],
        )

        return {"tracks": result}

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=502,
            detail="Unable to retrieve playlist tracks.",
        )


@app.delete("/library/playlists/{playlist_id}/tracks/{track_id}")
def remove_playlist_track(
    playlist_id: str,
    track_id: str,
    user: dict = Depends(get_current_user),
):
    try:
        remove_track_from_playlist(
            user["user_id"],
            playlist_id,
            track_id,
            user["access_token"],
        )

        return {"message": "Track removed from playlist."}

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=400,
            detail="Unable to remove track from playlist.",
        )


@app.put("/library/playlists/{playlist_id}/tracks/reorder")
def reorder_tracks(
    playlist_id: str,
    request: PlaylistReorderRequest,
    user: dict = Depends(get_current_user),
):
    try:
        result = reorder_playlist_tracks(
            user["user_id"],
            playlist_id,
            request.track_ids,
            user["access_token"],
        )

        return {
            "message": "Playlist order updated.",
            "data": result,
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=400,
            detail="Unable to reorder playlist tracks.",
        )


# --------------------------------------------------
# Listening history endpoints
# --------------------------------------------------

@app.post("/listening-history")
def record_listening_event(
    request: ListeningHistoryRequest,
    user: dict = Depends(get_current_user),
):
    try:
        result = save_listening_event(
            user_id=user["user_id"],
            track_id=request.track_id,
            track_name=request.track_name,
            artist_name=request.artist_name,
            listened_seconds=request.listened_seconds,
            access_token=user["access_token"],
        )

        return {
            "message": "Listening event saved successfully.",
            "data": result,
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=400,
            detail="Unable to save listening history.",
        )

    except httpx.RequestError:
        raise HTTPException(
            status_code=502,
            detail="Could not connect to the listening history service.",
        )


@app.get("/listening-history")
def fetch_listening_history(
    limit: int = Query(default=100, ge=1, le=500),
    user: dict = Depends(get_current_user),
):
    try:
        result = get_user_listening_history(
            user_id=user["user_id"],
            access_token=user["access_token"],
            limit=limit,
        )

        return {"listening_history": result}

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=502,
            detail="Unable to retrieve listening history.",
        )

    except httpx.RequestError:
        raise HTTPException(
            status_code=502,
            detail="Could not connect to the listening history service.",
        )


@app.delete("/listening-history")
def clear_listening_history(user: dict = Depends(get_current_user)):
    try:
        result = delete_listening_history(
            user_id=user["user_id"],
            access_token=user["access_token"],
        )

        return {
            "message": "Listening history cleared successfully.",
            "data": result,
        }

    except httpx.HTTPStatusError:
        raise HTTPException(
            status_code=502,
            detail="Unable to clear listening history.",
        )

    except httpx.RequestError:
        raise HTTPException(
            status_code=502,
            detail="Could not connect to the listening history service.",
        )
