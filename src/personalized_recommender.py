
from src.recommendation_engine import recommend_by_mood
from src.feedback import get_user_feedback
from src.feature_engineering import transform_audio_features
from src.personalization import personalize_recommendations


def get_personalized_recommendations(
    mood,
    df,
    scaler,
    tempo_median,
    user_id,
    access_token,
    top_n=10,
    candidate_pool_size=50,
    min_feedback=3,
    preference_weight=0.30
):
    """
    Generate mood-based recommendations and personalize
    their ranking using the user's stored feedback.
    """

    if candidate_pool_size < top_n:
        raise ValueError(
            "candidate_pool_size must be at least top_n."
        )

    # Step 1: Generate baseline mood recommendations
    candidates = recommend_by_mood(
        mood=mood,
        df=df,
        top_n=candidate_pool_size,
        scaler=scaler,
        tempo_median=tempo_median
    )

    # Step 2: Retrieve the user's feedback from Supabase
    feedback_records = get_user_feedback(
        user_id,
        access_token
    )

    # Step 3: Transform dataset using the fitted scaler
    X_scaled = transform_audio_features(
        df,
        scaler,
        tempo_median
    )

    # Step 4: Personalize the recommendation ranking
    personalized = personalize_recommendations(
        candidates=candidates,
        df=df,
        X_scaled=X_scaled,
        feedback_records=feedback_records,
        score_column="mood_distance",
        top_n=top_n,
        min_feedback=min_feedback,
        preference_weight=preference_weight
    )

    return personalized
