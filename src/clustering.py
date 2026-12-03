
from sklearn.cluster import KMeans
import joblib
import os


def train_kmeans(X_scaled, n_clusters=7, random_state=42):
    """
    Train a K-Means clustering model.

    Args:
        X_scaled: Standardised audio feature matrix
        n_clusters: Number of clusters
        random_state: Seed for reproducibility

    Returns:
        Trained K-Means model
        Cluster labels
    """

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(X_scaled)

    return kmeans, cluster_labels


def save_kmeans_model(kmeans, model_path="models/kmeans_model.pkl"):
    """Save the trained K-Means model."""

    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    joblib.dump(kmeans, model_path)

    print(f"K-Means model saved at: {model_path}")


def load_kmeans_model(model_path="models/kmeans_model.pkl"):
    """Load a previously trained K-Means model."""

    return joblib.load(model_path)


def predict_clusters(kmeans, X_scaled):
    """Assign cluster labels to songs using a trained model."""

    return kmeans.predict(X_scaled)


def save_pipeline_artifacts(
    kmeans,
    scaler,
    tempo_median,
    model_dir="models"
):
    """
    Save all artifacts required for consistent
    clustering predictions.
    """

    from src.feature_engineering import AUDIO_FEATURES

    os.makedirs(model_dir, exist_ok=True)

    # Save trained K-Means model
    joblib.dump(
        kmeans,
        os.path.join(model_dir, "kmeans_model.pkl")
    )

    # Save fitted scaler
    joblib.dump(
        scaler,
        os.path.join(model_dir, "scaler.pkl")
    )

    # Save preprocessing configuration
    config = {
        "tempo_median": tempo_median,
        "audio_features": AUDIO_FEATURES
    }

    joblib.dump(
        config,
        os.path.join(model_dir, "preprocessing_config.pkl")
    )

    print("All pipeline artifacts saved successfully!")


def load_pipeline_artifacts(model_dir="models"):
    """Load all saved pipeline artifacts."""

    kmeans = joblib.load(
        os.path.join(model_dir, "kmeans_model.pkl")
    )

    scaler = joblib.load(
        os.path.join(model_dir, "scaler.pkl")
    )

    config = joblib.load(
        os.path.join(model_dir, "preprocessing_config.pkl")
    )

    return kmeans, scaler, config
