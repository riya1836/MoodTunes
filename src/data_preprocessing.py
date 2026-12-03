
import pandas as pd


def load_and_prepare_tracks(file_path):
    """
    Load the Spotify dataset and prepare a catalogue
    containing one row per unique track.
    """

    # Load dataset
    df = pd.read_csv(file_path)

    # Remove unnecessary exported index column
    df = df.drop(columns=["Unnamed: 0"], errors="ignore")

    # Preserve all genres associated with each track
    genre_mapping = (
        df.groupby("track_id")["track_genre"]
        .agg(lambda genres: sorted(set(genres)))
    )

    # Keep one row per unique track
    df_unique = df.drop_duplicates(subset="track_id").copy()

    # Attach consolidated genre information
    df_unique["genres"] = df_unique["track_id"].map(genre_mapping)

    # Consolidate popularity using the maximum observed value
    popularity_mapping = df.groupby("track_id")["popularity"].max()
    df_unique["popularity"] = df_unique["track_id"].map(popularity_mapping)

    # Remove original single-genre column
    df_unique = df_unique.drop(columns=["track_genre"])

    # Convert duration from milliseconds to minutes
    df_unique["duration_min"] = df_unique["duration_ms"] / 60000

    # Reset row indices
    df_unique = df_unique.reset_index(drop=True)

    return df_unique
