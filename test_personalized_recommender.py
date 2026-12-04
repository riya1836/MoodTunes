
import pandas as pd

from src.auth import login_user
from src.database import client
from src.personalized_recommender import (
    get_personalized_recommendations
)
from src.clustering import load_pipeline_artifacts
from src.data_preprocessing import load_and_prepare_tracks


# 1. Load dataset
df = load_and_prepare_tracks(
    "data/raw/spotify_tracks_cleaned.csv"
)

# 2. Load saved model artifacts
kmeans, scaler, preprocessing_config = load_pipeline_artifacts(
    model_dir="models"
)

tempo_median = preprocessing_config["tempo_median"]

# 3. Authenticate user
email = input("Email: ")
password = input("Password: ")

try:
    login_result = login_user(email, password)

    user_id = login_result["user"]["id"]
    access_token = login_result["access_token"]

    print("\nLogin successful!")

    # 4. Generate personalized recommendations
    mood = input(
        "Choose mood (Happy, Calm, Sad, Energetic, Focus): "
    )

    recommendations = get_personalized_recommendations(
        mood=mood,
        df=df,
        scaler=scaler,
        tempo_median=tempo_median,
        user_id=user_id,
        access_token=access_token,
        top_n=10,
        candidate_pool_size=50,
        min_feedback=3,
        preference_weight=0.30
    )

    print("\nPersonalized recommendations:")
    print(recommendations.to_string(index=False))

    print("\nRecommendation generation successful!")

except Exception as error:
    print("\nTest failed.")
    print("Error:", error)

finally:
    client.close()
