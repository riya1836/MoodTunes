
import pandas as pd

from src.personalization import (
    personalize_recommendations,
    apply_artist_diversity
)
from src.feature_engineering import AUDIO_FEATURES


# Dataset containing liked, disliked and candidate tracks
df = pd.DataFrame({
    "track_id": [
        "liked_1",
        "liked_2",
        "disliked_1",
        "candidate_A",
        "candidate_B"
    ]
})

# Synthetic standardized audio features
X_scaled = pd.DataFrame([
    [1] * 9,       # Liked song 1
    [0.9] * 9,     # Liked song 2
    [-1] * 9,      # Disliked song
    [0.95] * 9,    # Candidate A: similar to liked songs
    [-0.95] * 9    # Candidate B: similar to disliked song
], columns=AUDIO_FEATURES)

# Baseline recommendations:
# Candidate B ranks first because it has a lower mood distance.
candidates = pd.DataFrame({
    "track_id": ["candidate_B", "candidate_A"],
    "track_name": ["Candidate B", "Candidate A"],
    "mood_distance": [0.1, 0.8]
})

# Three feedback records meet the minimum threshold
feedback_records = [
    {"track_id": "liked_1", "feedback": 1},
    {"track_id": "liked_2", "feedback": 1},
    {"track_id": "disliked_1", "feedback": -1}
]

# Test personalization
results = personalize_recommendations(
    candidates=candidates,
    df=df,
    X_scaled=X_scaled,
    feedback_records=feedback_records,
    preference_weight=0.8
)

print("Personalized recommendations:")
print(results[["track_id", "preference_score", "final_score"]])

# Candidate A should now rank first
assert results.iloc[0]["track_id"] == "candidate_A"

# Test insufficient feedback fallback
fallback = personalize_recommendations(
    candidates=candidates,
    df=df,
    X_scaled=X_scaled,
    feedback_records=feedback_records[:2],
    min_feedback=3
)

# With insufficient feedback, baseline ranking should be preserved.
assert fallback["track_id"].tolist() == [
    "candidate_B", "candidate_A"
]

assert "final_score" not in fallback.columns

# Test that previously rated tracks are excluded

rated_candidates = pd.concat([
    candidates,
    pd.DataFrame({
        "track_id": ["liked_1"],
        "track_name": ["Previously liked song"],
        "mood_distance": [0.05]
    })
], ignore_index=True)

filtered_results = personalize_recommendations(
    candidates=rated_candidates,
    df=df,
    X_scaled=X_scaled,
    feedback_records=feedback_records,
    min_feedback=3
)

assert "liked_1" not in filtered_results["track_id"].tolist()

print("Rated-track exclusion test passed!")

print("\nAll reranking tests passed!")

# Test artist diversity

artist_candidates = pd.DataFrame({
    "track_id": ["song_1", "song_2", "song_3", "song_4"],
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

print("Artist diversity test passed!")