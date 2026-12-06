import re
import unicodedata
import numpy as np
import pandas as pd

from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity

from src.feedback import get_user_feedback
from src.library import (
    get_saved_tracks,
    get_playlists,
    get_playlist_tracks,
)
from src.listening_history import get_user_listening_history


# ============================================================
# 1. USER INTERACTION WEIGHTS
# ============================================================

LIKE_WEIGHT = 3.0
DISLIKE_WEIGHT = -4.0
SAVE_WEIGHT = 2.0
PLAYLIST_WEIGHT = 2.0
LISTEN_WEIGHT = 1.5

MIN_LISTEN_SECONDS = 20


# ============================================================
# 2. RECOMMENDATION WEIGHTS
# ============================================================

AUDIO_WEIGHT = 0.50
ARTIST_WEIGHT = 0.30
GENRE_WEIGHT = 0.20

MAX_TRACKS_PER_ARTIST = 2



# ============================================================
# 3. GENERAL HELPER FUNCTIONS
# ============================================================

def normalize_track_id(track_id):
    """Convert track IDs into consistent strings."""

    if track_id is None:
        return None

    try:
        if pd.isna(track_id):
            return None
    except (TypeError, ValueError):
        pass

    track_id = str(track_id).strip()
    return track_id if track_id else None


def split_metadata(value):
    """
    Convert artist or genre metadata into a set of
    lowercase tokens.

    Supports semicolon-separated strings and list-like values.
    """

    if value is None:
        return set()

    try:
        if pd.isna(value):
            return set()
    except (TypeError, ValueError):
        pass

    if isinstance(value, (list, tuple, set, np.ndarray)):
        values = value
    else:
        values = str(value).split(";")

    tokens = set()

    for item in values:
        if item is None:
            continue

        try:
            if pd.isna(item):
                continue
        except (TypeError, ValueError):
            pass

        token = str(item).strip().casefold()

        if token:
            tokens.add(token)

    return tokens


def normalize_identity_text(value):
    """
    Normalize text for duplicate-song detection.

    Case, accents, punctuation and repeated whitespace do not
    create separate identities.
    """

    if value is None:
        return ""

    text = str(value).casefold().strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(
        character
        for character in text
        if not unicodedata.combining(character)
    )

    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def build_song_identity(track_name, artists):
    """
    Create a canonical identity from normalized song title
    and its artist set.

    Different Spotify IDs for the same title and artist(s)
    will share the same identity.
    """

    normalized_title = normalize_identity_text(track_name)

    # A title may include a featured-artist suffix while the
    # artist column already contains the artist information.
    normalized_title = re.sub(
        r"\b(feat|ft|featuring)\b.*$",
        "",
        normalized_title
    ).strip()

    normalized_artists = tuple(
        sorted(
            normalize_identity_text(artist)
            for artist in split_metadata(artists)
            if normalize_identity_text(artist)
        )
    )

    if not normalized_title or not normalized_artists:
        return None

    return normalized_title, normalized_artists


# ============================================================
# 4. RETRIEVE USER INTERACTIONS
# ============================================================

def get_user_interactions(user_id, access_token):
    """
    Retrieve preference signals from likes/dislikes, saved
    tracks, playlists and qualifying listening history.

    Priority:
        Like/Dislike > Saved > Playlist > Listening history

    Each distinct track contributes once.
    Explicit feedback overrides implicit signals.
    """

    feedback_records = get_user_feedback(user_id, access_token)
    saved_records = get_saved_tracks(user_id, access_token)
    playlists = get_playlists(user_id, access_token)

    listening_records = get_user_listening_history(
        user_id,
        access_token,
        limit=100
    )

    feedback_by_track = {}

    for record in feedback_records:
        track_id = normalize_track_id(record.get("track_id"))

        if track_id is not None:
            feedback_by_track[track_id] = int(record["feedback"])

    saved_track_ids = set()

    for record in saved_records:
        track_id = normalize_track_id(record.get("track_id"))

        if track_id is not None:
            saved_track_ids.add(track_id)

    playlist_track_ids = set()

    for playlist in playlists:
        playlist_id = playlist.get("id")

        if not playlist_id:
            continue

        tracks = get_playlist_tracks(
            user_id,
            playlist_id,
            access_token
        )

        for record in tracks:
            track_id = normalize_track_id(record.get("track_id"))

            if track_id is not None:
                playlist_track_ids.add(track_id)

    listened_track_ids = set()

    for record in listening_records:
        track_id = normalize_track_id(record.get("track_id"))

        if track_id is None:
            continue

        listened_seconds = int(
            record.get("listened_seconds", 0) or 0
        )

        if listened_seconds >= MIN_LISTEN_SECONDS:
            listened_track_ids.add(track_id)

    all_track_ids = (
        set(feedback_by_track)
        | saved_track_ids
        | playlist_track_ids
        | listened_track_ids
    )

    track_weights = {}

    for track_id in all_track_ids:
        if track_id in feedback_by_track:
            feedback = feedback_by_track[track_id]
            track_weights[track_id] = (
                LIKE_WEIGHT if feedback == 1
                else DISLIKE_WEIGHT
            )

        elif track_id in saved_track_ids:
            track_weights[track_id] = SAVE_WEIGHT

        elif track_id in playlist_track_ids:
            track_weights[track_id] = PLAYLIST_WEIGHT

        elif track_id in listened_track_ids:
            track_weights[track_id] = LISTEN_WEIGHT


    return track_weights


# ============================================================
# 5. BUILD TRACK CATALOGUE
# ============================================================

def build_track_catalogue(df):
    """
    Build one catalogue entry per unique track ID.

    Preserve all artist and genre associations for duplicate
    track IDs. Supports both 'track_genre' and 'genres'.
    """

    if "track_id" not in df.columns:
        raise ValueError("Dataset must contain track_id.")

    if "artists" not in df.columns:
        raise ValueError("Dataset must contain artists.")

    track_positions = {}
    track_metadata = {}

    genre_columns = [
        column
        for column in ("track_genre", "genres")
        if column in df.columns
    ]

    for position, row in enumerate(df.itertuples(index=False)):
        track_id = normalize_track_id(getattr(row, "track_id"))

        if track_id is None:
            continue

        if track_id not in track_positions:
            track_positions[track_id] = position
            track_metadata[track_id] = {
                "artists": set(),
                "genres": set()
            }

        track_metadata[track_id]["artists"].update(
            split_metadata(getattr(row, "artists"))
        )

        for column in genre_columns:
            track_metadata[track_id]["genres"].update(
                split_metadata(getattr(row, column))
            )

    return track_positions, track_metadata


def _build_compact_track_catalogue(df):
    """
    Build a compact catalogue for the recommendation path.

    Token sets are stored in position-aligned lists instead of nested
    dictionaries keyed by every track ID. Duplicate track IDs still
    merge all artist and genre associations into their first row.
    """
    track_positions = {}
    artist_tokens_by_position = [None] * len(df)
    genre_tokens_by_position = [None] * len(df)

    genre_columns = [
        column
        for column in ("track_genre", "genres")
        if column in df.columns
    ]

    for position, row in enumerate(df.itertuples(index=False)):
        track_id = normalize_track_id(getattr(row, "track_id"))

        if track_id is None:
            continue

        if track_id not in track_positions:
            track_positions[track_id] = position
            artist_tokens_by_position[position] = set()
            genre_tokens_by_position[position] = set()

        catalogue_position = track_positions[track_id]

        artist_tokens_by_position[catalogue_position].update(
            split_metadata(getattr(row, "artists"))
        )

        for column in genre_columns:
            genre_tokens_by_position[catalogue_position].update(
                split_metadata(getattr(row, column))
            )

    return (
        track_positions,
        artist_tokens_by_position,
        genre_tokens_by_position,
    )


def _build_compact_token_preferences(
    track_weights,
    track_positions,
    tokens_by_position,
):
    """Build weighted token preferences without per-track metadata dicts."""
    positive_preferences = defaultdict(float)
    negative_preferences = defaultdict(float)

    for track_id, weight in track_weights.items():
        position = track_positions.get(track_id)

        if position is None:
            continue

        tokens = tokens_by_position[position]

        if not tokens:
            continue

        target = positive_preferences if weight > 0 else negative_preferences
        token_weight = abs(weight) / len(tokens)

        for token in tokens:
            target[token] += token_weight

    return dict(positive_preferences), dict(negative_preferences)


def _calculate_compact_metadata_scores(
    candidate_positions,
    tokens_by_position,
    positive_preferences,
    negative_preferences,
):
    """Score candidates directly from position-aligned token sets."""
    normalized_positive = normalize_token_preferences(positive_preferences)
    normalized_negative = normalize_token_preferences(negative_preferences)

    scores = np.zeros(len(candidate_positions), dtype=float)

    for index, position in enumerate(candidate_positions):
        tokens = tokens_by_position[position]

        if not tokens:
            continue

        token_score = sum(
            normalized_positive.get(token, 0.0)
            - normalized_negative.get(token, 0.0)
            for token in tokens
        )

        scores[index] = token_score / len(tokens)

    return scores


def _chunked_cosine_similarity(X, positions, profile, chunk_size=8192):
    """
    Calculate cosine similarity in batches to avoid copying the entire
    candidate feature matrix into memory at once.
    """
    scores = np.empty(len(positions), dtype=float)

    for start in range(0, len(positions), chunk_size):
        end = min(start + chunk_size, len(positions))
        batch_positions = positions[start:end]
        scores[start:end] = cosine_similarity(
            X[batch_positions],
            profile,
        ).ravel()

    return scores


# ============================================================
# 6. BUILD ARTIST AND GENRE PREFERENCE PROFILES
# ============================================================

def build_token_preferences(track_weights, track_metadata, token_type):
    """Build weighted positive and negative artist/genre profiles."""

    positive_preferences = defaultdict(float)
    negative_preferences = defaultdict(float)

    for track_id, weight in track_weights.items():
        metadata = track_metadata.get(track_id)

        if not metadata:
            continue

        tokens = metadata.get(token_type, set())

        if not tokens:
            continue

        target = (
            positive_preferences
            if weight > 0
            else negative_preferences
        )

        token_weight = abs(weight) / len(tokens)

        for token in tokens:
            target[token] += token_weight

    return dict(positive_preferences), dict(negative_preferences)


# ============================================================
# 7. NORMALIZE TOKEN PREFERENCES
# ============================================================

def normalize_token_preferences(preferences):
    """
    Normalize each token relative to the strongest preference
    in the same category. The strongest preference becomes 1.0.
    """

    if not preferences:
        return {}

    maximum_weight = max(preferences.values())

    if maximum_weight <= 0:
        return {}

    return {
        token: weight / maximum_weight
        for token, weight in preferences.items()
    }


# ============================================================
# 8. CALCULATE ARTIST AND GENRE SCORES
# ============================================================

def calculate_metadata_score(
    candidate_ids,
    candidate_metadata,
    positive_preferences,
    negative_preferences
):
    """
    Calculate metadata scores.

    Positive and negative profiles are normalized separately.
    Candidate tokens are averaged to avoid inflated scores for
    collaborations or tracks with multiple genre labels.
    """

    normalized_positive = normalize_token_preferences(
        positive_preferences
    )

    normalized_negative = normalize_token_preferences(
        negative_preferences
    )

    scores = []

    for track_id in candidate_ids:
        metadata = candidate_metadata.get(track_id, {})
        tokens = metadata.get("current_tokens", set())

        if not tokens:
            scores.append(0.0)
            continue

        token_scores = []

        for token in tokens:
            positive_score = normalized_positive.get(token, 0.0)
            negative_score = normalized_negative.get(token, 0.0)

            token_scores.append(
                positive_score - negative_score
            )

        scores.append(float(np.mean(token_scores)))

    return np.asarray(scores, dtype=float)






# ============================================================
# 9. DEDUPLICATE SONGS
# ============================================================

def deduplicate_recommendations(recommendations):
    """
    Remove duplicate song identities even when Spotify IDs differ.

    Identity is based on normalized track title and artist set.
    When duplicates exist, retain the row with the highest
    preference score.
    """

    if recommendations.empty:
        return recommendations.copy()

    result = recommendations.copy()

    result["_song_identity"] = result.apply(
        lambda row: build_song_identity(
            row.get("track_name"),
            row.get("artists")
        ),
        axis=1
    )

    # Rows without a usable title/artist identity are retained;
    # they cannot safely be classified as duplicates.
    identifiable = result["_song_identity"].notna()

    identified_rows = result.loc[identifiable].copy()
    unidentified_rows = result.loc[~identifiable].copy()

    if not identified_rows.empty:
        identified_rows = identified_rows.sort_values(
            "preference_score",
            ascending=False,
            kind="stable"
        )

        identified_rows = identified_rows.drop_duplicates(
            subset=["_song_identity"],
            keep="first"
        )

    result = pd.concat(
        [identified_rows, unidentified_rows],
        ignore_index=True
    )

    return result.drop(
        columns=["_song_identity"],
        errors="ignore"
    )


# ============================================================
# 10. ARTIST DIVERSITY
# ============================================================

def apply_artist_diversity(
    recommendations,
    top_n,
    max_per_artist=MAX_TRACKS_PER_ARTIST
):
    """
    Allow up to two recommendations per artist before
    prioritising other artists.
    """

    selected = []
    skipped = []
    artist_counts = defaultdict(int)

    for _, row in recommendations.iterrows():
        artists = split_metadata(row.get("artists", ""))

        if not artists:
            selected.append(row)

        elif all(
            artist_counts[artist] < max_per_artist
            for artist in artists
        ):
            selected.append(row)

            for artist in artists:
                artist_counts[artist] += 1

        else:
            skipped.append(row)

        if len(selected) >= top_n:
            break

    if len(selected) < top_n:
        for row in skipped:
            selected.append(row)

            if len(selected) >= top_n:
                break

    if not selected:
        return recommendations.head(top_n).copy()

    return pd.DataFrame(selected).reset_index(drop=True)


# ============================================================
# 11. DEBUG PREFERENCE PROFILES
# ============================================================



# ============================================================
# 11B. RECOMMENDATION DISTRIBUTION DIAGNOSTICS
# ============================================================





# ============================================================
# 12. MAIN MADE FOR YOU RECOMMENDER
# ============================================================

def get_made_for_you_recommendations(
    user_id,
    access_token,
    df,
    X_scaled,
    top_n=10
):
    """
    Generate hybrid personalised music recommendations.

    Recommendation signals:
        Audio similarity:  50%
        Artist preference: 30%
        Genre preference:  20%

    Listening activity qualifies after 20 seconds.
    Each distinct interacted track contributes once.
    Duplicate song identities are removed before ranking.
    """

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    if df.empty:
        return df.copy()

    if "track_id" not in df.columns:
        raise ValueError("Dataset must contain track_id.")

    if "artists" not in df.columns:
        raise ValueError("Dataset must contain artists.")

    if "track_name" not in df.columns:
        raise ValueError("Dataset must contain track_name.")

    if len(df) != len(X_scaled):
        raise ValueError(
            "Dataset and scaled feature matrix must have equal lengths."
        )

    X = np.asarray(X_scaled, dtype=float)

    if not np.isfinite(X).all():
        raise ValueError(
            "Scaled audio features contain invalid values."
        )

    # STEP 1: Retrieve user interactions.
    track_weights = get_user_interactions(
        user_id,
        access_token
    )

    # STEP 2: Build unique-track catalogue.
    (
        track_positions,
        artist_tokens_by_position,
        genre_tokens_by_position,
    ) = _build_compact_track_catalogue(df)

    # STEP 3: Match interactions with dataset tracks.
    positive_positions = []
    positive_weights = []

    negative_positions = []
    negative_weights = []

    interacted_track_ids = set()

    for track_id, weight in track_weights.items():
        position = track_positions.get(track_id)

        if position is None:
            continue

        interacted_track_ids.add(track_id)

        if weight > 0:
            positive_positions.append(position)
            positive_weights.append(weight)

        elif weight < 0:
            negative_positions.append(position)
            negative_weights.append(abs(weight))

    # STEP 4: Cold-start fallback.
    if not positive_positions and not negative_positions:
        fallback_positions = list(track_positions.values())
        fallback = df.iloc[fallback_positions].copy()

        if "popularity" in fallback.columns:
            fallback = fallback.sort_values(
                "popularity",
                ascending=False,
                kind="stable"
            )

        fallback["audio_preference_score"] = 0.0
        fallback["artist_preference_score"] = 0.0
        fallback["genre_preference_score"] = 0.0
        fallback["preference_score"] = 0.0
        fallback["recommendation_basis"] = "discovery"

        fallback = deduplicate_recommendations(fallback)

        return apply_artist_diversity(
            fallback,
            top_n
        ).head(top_n).reset_index(drop=True)

    # STEP 5: Build audio preference profiles.
    positive_profile = None
    negative_profile = None

    if positive_positions:
        positive_profile = np.average(
            X[positive_positions],
            axis=0,
            weights=positive_weights
        ).reshape(1, -1)

    if negative_positions:
        negative_profile = np.average(
            X[negative_positions],
            axis=0,
            weights=negative_weights
        ).reshape(1, -1)

    # STEP 6: Build artist and genre preferences.
    positive_artists, negative_artists = _build_compact_token_preferences(
        track_weights,
        track_positions,
        artist_tokens_by_position,
    )

    positive_genres, negative_genres = _build_compact_token_preferences(
        track_weights,
        track_positions,
        genre_tokens_by_position,
    )

    # STEP 7: Print debugging information.

    # STEP 8: Exclude previously interacted track IDs.
    candidate_track_ids = [
        track_id
        for track_id in track_positions
        if track_id not in interacted_track_ids
    ]

    if not candidate_track_ids:
        return df.iloc[0:0].copy()

    candidate_positions = [
        track_positions[track_id]
        for track_id in candidate_track_ids
    ]

    candidates = df.iloc[candidate_positions].copy()

    # STEP 9: Calculate audio similarity in batches.
    # This avoids allocating a second full-size candidate feature matrix.
    audio_scores = np.zeros(len(candidate_positions), dtype=float)

    if positive_profile is not None:
        audio_scores += _chunked_cosine_similarity(
            X,
            candidate_positions,
            positive_profile,
        )

    if negative_profile is not None:
        audio_scores -= _chunked_cosine_similarity(
            X,
            candidate_positions,
            negative_profile,
        )

    # STEP 10: Calculate artist preference scores directly from
    # position-aligned token sets; no candidate metadata dictionaries.
    artist_scores = _calculate_compact_metadata_scores(
        candidate_positions,
        artist_tokens_by_position,
        positive_artists,
        negative_artists,
    )

    # STEP 10A: Diagnose candidates matching a disliked artist.
    # This is diagnostic only; it does not change recommendation scores.

    # STEP 11: Calculate genre preference scores.
    genre_scores = _calculate_compact_metadata_scores(
        candidate_positions,
        genre_tokens_by_position,
        positive_genres,
        negative_genres,
    )



    # STEP 12: Combine recommendation signals.
    candidates["audio_preference_score"] = audio_scores
    candidates["artist_preference_score"] = artist_scores
    candidates["genre_preference_score"] = genre_scores

    candidates["preference_score"] = (
        AUDIO_WEIGHT * audio_scores
        + ARTIST_WEIGHT * artist_scores
        + GENRE_WEIGHT * genre_scores
    )

    candidates["recommendation_basis"] = "hybrid_personalization"

    # STEP 13: Remove duplicate songs before ranking and diversity.
    candidates = deduplicate_recommendations(candidates)

    # STEP 14: Rank candidates.
    candidates = candidates.sort_values(
        "preference_score",
        ascending=False,
        kind="stable"
    )

    # STEP 15: Build the actual API recommendations.
    # The API response remains controlled by the requested top_n.
    recommendations = apply_artist_diversity(
        candidates,
        top_n
    )

    recommendations = recommendations.head(
        top_n
    ).reset_index(drop=True)


    return recommendations
