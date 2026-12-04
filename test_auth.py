import httpx
from src.auth import register_user, login_user
import getpass
from src.database import client


email = input("Enter your test email: ")
password = getpass.getpass("Enter your password: ")

print("\n1. Register")
print("2. Login")

choice = input("Choose an option: ")

try:
    if choice == "1":
        result = register_user(email, password)

        print("\nRegistration request successful!")

        if result.get("session"):
            print("Access token received.")
        else:
            print("Check your email to confirm your account.")

    elif choice == "2":
        result = login_user(email, password)

        print("\nLogin successful!")

        user_id = result["user"]["id"]
        access_token = result["access_token"]

        print("User ID:", user_id)

        # Fetch the authenticated user's profile
        response = client.get(
            "/rest/v1/profiles",
            params={
                "select": "id,display_name,created_at",
                "id": f"eq.{user_id}"
            },
            headers={
                "Authorization": f"Bearer {access_token}"
            }
        )

        response.raise_for_status()

        print("\nProfile database response:")
        print(response.json())

    else:
        print("Invalid choice.")

except httpx.HTTPStatusError as error:
    print("\nAuthentication failed.")
    print("Status code:", error.response.status_code)
    print("Details:", error.response.text)

except Exception as error:
    print("\nUnexpected error:", error)
