
from pathlib import Path
import sys

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import load_and_prepare_tracks
from src.clustering import load_pipeline_artifacts
from src.feature_engineering import transform_audio_features
from src.recommendation_engine import recommend_by_mood
from src.personalization import personalize_recommendations


# Configuration
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "spotify_tracks_cleaned.csv"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "personalization_evaluation_all_moods.csv"
)

MOODS = ["Happy", "Calm", "Energetic", "Sad", "Focus"]

TOP_N = 10
CANDIDATE_POOL_SIZE = 50
PREFERENCE_WEIGHT = 0.30
MIN_FEEDBACK = 3


def calculate_feedback_similarity(
    recommendations, df, X_scaled, feedback_records, feedback_type
):
    feedback_ids = [
        record["track_id"]
        for record in feedback_records
        if record["feedback"] == feedback_type
    ]

    if recommendations.empty or not feedback_ids:
        return 0.0

    positions = {
        track_id: index
        for index, track_id in enumerate(df["track_id"])
    }

    candidate_indices = [
        positions[track_id]
        for track_id in recommendations["track_id"]
        if track_id in positions
    ]

    feedback_indices = [
        positions[track_id]
        for track_id in feedback_ids
        if track_id in positions
    ]

    if not candidate_indices or not feedback_indices:
        return 0.0

    similarities = cosine_similarity(
        X_scaled.iloc[candidate_indices],
        X_scaled.iloc[feedback_indices]
    )

    return float(similarities.mean())


def calculate_artist_diversity(recommendations):
    artists = set()

    for artist_list in recommendations["artists"].dropna():
        for artist in str(artist_list).split(";"):
            artist = artist.strip().casefold()
            if artist:
                artists.add(artist)

    return len(artists)


def calculate_genre_diversity(recommendations):
    genres = set()

    if "genres" not in recommendations.columns:
        return 0

    for genre_list in recommendations["genres"].dropna():
        if isinstance(genre_list, list):
            genres.update(
                str(genre).strip().casefold()
                for genre in genre_list
                if str(genre).strip()
            )
        else:
            genres.update(
                genre.strip().casefold()
                for genre in str(genre_list).split(";")
                if genre.strip()
            )

    return len(genres)


def compare_rankings(baseline, personalized):
    baseline_ranks = {
        track_id: rank
        for rank, track_id in enumerate(baseline["track_id"], start=1)
    }

    personalized_ranks = {
        track_id: rank
        for rank, track_id in enumerate(personalized["track_id"], start=1)
    }

    common_tracks = set(baseline_ranks) & set(personalized_ranks)

    if not common_tracks:
        return 0, 0, 0.0

    rank_changes = [
        abs(baseline_ranks[track_id] - personalized_ranks[track_id])
        for track_id in common_tracks
    ]

    changed_positions = sum(change != 0 for change in rank_changes)
    average_rank_change = sum(rank_changes) / len(rank_changes)

    return len(common_tracks), changed_positions, average_rank_change


def main():
    print("Loading dataset and model artifacts...")

    df = load_and_prepare_tracks(DATA_PATH)

    _, scaler, preprocessing_config = load_pipeline_artifacts(
        model_dir=MODEL_DIR
    )

    tempo_median = preprocessing_config["tempo_median"]

    X_scaled = transform_audio_features(
        df, scaler, tempo_median
    )

    # Controlled synthetic feedback for testing.
    # These labels are simulated, not actual user preferences.
    feedback_tracks = df.iloc[[100, 200, 300]]

    feedback_records = [
        {"track_id": feedback_tracks.iloc[0]["track_id"], "feedback": 1},
        {"track_id": feedback_tracks.iloc[1]["track_id"], "feedback": 1},
        {"track_id": feedback_tracks.iloc[2]["track_id"], "feedback": -1},
    ]

    rated_ids = {
        record["track_id"] for record in feedback_records
    }

    print("\nSynthetic feedback:")
    print("Likes: 2 | Dislikes: 1")

    evaluation_results = []

    for mood in MOODS:
        print(f"\n{'=' * 50}")
        print(f"Evaluating mood: {mood}")
        print("=" * 50)

        candidates = recommend_by_mood(
            mood=mood,
            df=df,
            top_n=CANDIDATE_POOL_SIZE,
            scaler=scaler,
            tempo_median=tempo_median
        )

        # Exclude rated tracks from both systems for a fair comparison.
        unrated_candidates = candidates[
            ~candidates["track_id"].isin(rated_ids)
        ].copy()

        baseline = unrated_candidates.head(TOP_N).copy()

        personalized = personalize_recommendations(
            candidates=candidates,
            df=df,
            X_scaled=X_scaled,
            feedback_records=feedback_records,
            score_column="mood_distance",
            top_n=TOP_N,
            min_feedback=MIN_FEEDBACK,
            preference_weight=PREFERENCE_WEIGHT
        )

        common_count, changed_positions, avg_rank_change = (
            compare_rankings(baseline, personalized)
        )

        result = {
            "mood": mood,

            "baseline_avg_mood_distance":
                baseline["mood_distance"].mean(),

            "personalized_avg_mood_distance":
                personalized["mood_distance"].mean(),

            "baseline_liked_similarity":
                calculate_feedback_similarity(
                    baseline, df, X_scaled, feedback_records, 1
                ),

            "personalized_liked_similarity":
                calculate_feedback_similarity(
                    personalized, df, X_scaled, feedback_records, 1
                ),

            "baseline_disliked_similarity":
                calculate_feedback_similarity(
                    baseline, df, X_scaled, feedback_records, -1
                ),

            "personalized_disliked_similarity":
                calculate_feedback_similarity(
                    personalized, df, X_scaled, feedback_records, -1
                ),

            "baseline_artist_diversity":
                calculate_artist_diversity(baseline),

            "personalized_artist_diversity":
                calculate_artist_diversity(personalized),

            "baseline_genre_diversity":
                calculate_genre_diversity(baseline),

            "personalized_genre_diversity":
                calculate_genre_diversity(personalized),

            "common_top_n_tracks": common_count,
            "changed_positions": changed_positions,
            "average_absolute_rank_change": avg_rank_change,

            "personalized_average_preference_score":
                personalized["preference_score"].mean()
                if "preference_score" in personalized.columns
                else 0.0
        }

        evaluation_results.append(result)

        print(f"Baseline mood distance: {result['baseline_avg_mood_distance']:.4f}")
        print(f"Personalized mood distance: {result['personalized_avg_mood_distance']:.4f}")
        print(f"Liked similarity: {result['baseline_liked_similarity']:.4f} -> {result['personalized_liked_similarity']:.4f}")
        print(f"Disliked similarity: {result['baseline_disliked_similarity']:.4f} -> {result['personalized_disliked_similarity']:.4f}")
        print(f"Changed ranking positions: {changed_positions}")

    results_df = pd.DataFrame(evaluation_results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 50)
    print("ALL MOODS EVALUATED")
    print("=" * 50)

    print(
        results_df[
            [
                "mood",
                "baseline_avg_mood_distance",
                "personalized_avg_mood_distance",
                "baseline_liked_similarity",
                "personalized_liked_similarity",
                "baseline_disliked_similarity",
                "personalized_disliked_similarity"
            ]
        ].to_string(index=False)
    )

    print(f"\nConsolidated results saved to:\n{OUTPUT_PATH}")


if __name__ == "__main__":
    main()
