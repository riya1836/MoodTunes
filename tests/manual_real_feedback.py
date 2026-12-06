
from src.auth import login_user
from src.feedback import (
    save_feedback,
    get_user_feedback,
    delete_feedback
)
from src.database import client
from src.data_preprocessing import load_and_prepare_tracks


def run_real_feedback_test():
    """Manually test feedback operations against Supabase."""

    try:
        # Load dataset
        df = load_and_prepare_tracks(
            "data/raw/spotify_tracks_cleaned.csv"
        )

        if len(df) < 301:
            raise ValueError(
                "Dataset must contain at least 301 tracks."
            )

        # Authenticate user
        email = input("Enter your test email: ")
        password = input("Enter your password: ")

        result = login_user(email, password)

        user_id = result["user"]["id"]
        access_token = result["access_token"]

        print("\nLogin successful!")

        # Select three actual dataset tracks
        test_tracks = [
            (df.iloc[100]["track_id"], 1),
            (df.iloc[200]["track_id"], 1),
            (df.iloc[300]["track_id"], -1)
        ]

        # Check that these tracks have no existing feedback.
        existing_feedback = get_user_feedback(
            user_id,
            access_token
        )

        existing_track_ids = {
            str(record["track_id"])
            for record in existing_feedback
        }

        for track_id, _ in test_tracks:
            if str(track_id) in existing_track_ids:
                raise ValueError(
                    f"Track {track_id} already has feedback. "
                    "Choose different test tracks to avoid "
                    "overwriting existing feedback."
                )

        print("\nAdding temporary feedback:")

        saved_track_ids = []

        try:
            for track_id, feedback_value in test_tracks:

                save_feedback(
                    user_id,
                    track_id,
                    feedback_value,
                    access_token
                )

                saved_track_ids.append(track_id)

                print(f"{track_id}: {feedback_value}")

            print("\nTemporary feedback added successfully!")

            # Verify saved feedback
            updated_feedback = get_user_feedback(
                user_id,
                access_token
            )

            saved_records = {
                str(record["track_id"]): record["feedback"]
                for record in updated_feedback
            }

            for track_id, expected_feedback in test_tracks:
                assert saved_records.get(str(track_id)) == expected_feedback

            print("Feedback verification successful!")

        finally:
            # Remove only the temporary records created by this test.
            print("\nCleaning up temporary feedback...")

            for track_id in saved_track_ids:
                delete_feedback(
                    user_id,
                    track_id,
                    access_token
                )

            print("Temporary feedback cleanup completed.")

    finally:
        client.close()


if __name__ == "__main__":
    confirmation = input(
        "This test will temporarily write to your real "
        "Supabase database. Continue? (yes/no): "
    )

    if confirmation.strip().lower() == "yes":
        run_real_feedback_test()
    else:
        print("Test cancelled.")
