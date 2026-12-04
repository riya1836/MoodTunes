
from src.auth import login_user
from src.feedback import (
    save_feedback,
    get_user_feedback,
    delete_feedback
)

email = input("Email: ")
password = input("Password: ")

try:
    # Authenticate user
    result = login_user(email, password)

    user_id = result["user"]["id"]
    access_token = result["access_token"]

    print("\nLogin successful!")

    # Temporary test track ID
    track_id = "test_track_001"

    # Test 1: Save a like
    print("\n1. Saving a like...")
    print(save_feedback(user_id, track_id, 1, access_token))

    # Test 2: Change like to dislike
    print("\n2. Updating like to dislike...")
    print(save_feedback(user_id, track_id, -1, access_token))

    # Test 3: Retrieve feedback
    print("\n3. Retrieving feedback...")
    feedback = get_user_feedback(user_id, access_token)
    print(feedback)

    # Test 4: Delete feedback
    print("\n4. Deleting test feedback...")
    print(delete_feedback(user_id, track_id, access_token))

    print("\nAll feedback tests completed!")

except Exception as error:
    print("\nFeedback test failed.")
    print("Error:", error)
