from src.clustering import load_pipeline_artifacts
from src.data_preprocessing import load_and_prepare_tracks
from src.feature_engineering import prepare_audio_features
from src.recommendation_engine import (
    recommend_similar_songs,
    explain_recommendation,
    recommend_by_mood
)

# Load and prepare data
df = load_and_prepare_tracks(
    "data/raw/spotify_tracks_cleaned.csv"
)

X_scaled, scaler, tempo_median = prepare_audio_features(df)

# Load saved model artifacts
kmeans, scaler, config = load_pipeline_artifacts(
    model_dir="models"
)

tempo_median = config["tempo_median"]

print("Saved model artifacts loaded successfully!")

# Find selected song
selected = df[
    (df["track_name"].str.lower() == "comedy") &
    (df["artists"].str.lower().str.contains("gen hoshi", regex=False))
].iloc[0]

# Generate recommendations
recommendations = recommend_similar_songs(
    "comedy",
    "gen hoshi",
    df,
    X_scaled,
    top_n=5
)

print("Selected song:", selected["track_name"], "-", selected["artists"])
print("\nExplainable recommendations:\n")

# Explain each recommendation
for _, song in recommendations.iterrows():

    explanation = explain_recommendation(
        selected,
        df.loc[df["track_id"] == song["track_id"]].iloc[0]
    )

    print(song["track_name"], "-", song["artists"])
    print("Similarity score:", round(song["similarity_score"], 4))
    print("Explanation:", explanation)
    print("-" * 60)


# Test all mood profiles
moods = ["Happy", "Calm", "Sad", "Energetic", "Focus"]

print("\n\nMOOD-BASED RECOMMENDATIONS")
print("=" * 60)

for mood in moods:

    recommendations = recommend_by_mood(
        mood,
        df,
        top_n=5,
        scaler=scaler,
        tempo_median=tempo_median
    )

    print(f"\nMood: {mood}")
    print("-" * 40)

    for _, song in recommendations.iterrows():
        print(
            f"{song['track_name']} - {song['artists']}"
        )
        print(
            f"Musical profile distance: "
            f"{song['mood_distance']:.4f}"
        )
