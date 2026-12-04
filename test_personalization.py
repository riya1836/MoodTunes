
import pandas as pd

from src.personalization import personalize_recommendations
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
# Candidate B initially ranks first
candidates = pd.DataFrame({
    "track_id": ["candidate_A", "candidate_B"],
    "track_name": ["Candidate A", "Candidate B"],
    "mood_distance": [0.8, 0.1]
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

assert fallback["track_id"].tolist() == [
    "candidate_A", "candidate_B"
]

assert "final_score" not in fallback.columns

print("\nAll reranking tests passed!")
