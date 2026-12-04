
import os

import httpx
from dotenv import load_dotenv

from src.database import client, SUPABASE_URL

load_dotenv()


def register_user(email, password):
    response = client.post(
        "/auth/v1/signup",
        json={
            "email": email,
            "password": password,
        },
    )
    response.raise_for_status()
    return response.json()


def login_user(email, password):
    response = client.post(
        "/auth/v1/token?grant_type=password",
        json={
            "email": email,
            "password": password,
        },
    )
    response.raise_for_status()
    return response.json()


def update_user_password(current_password, new_password, access_token):
    """
    Verify the current password and update it.
    """

    # Retrieve the currently authenticated user's details.
    user_response = client.get(
        "/auth/v1/user",
        headers={
            "Authorization": f"Bearer {access_token}",
        },
    )
    user_response.raise_for_status()

    user_data = user_response.json()
    email = user_data.get("email")

    if not email:
        raise RuntimeError(
            "Unable to retrieve the account email."
        )

    # Verify that the current password is correct.
    verification_response = client.post(
        "/auth/v1/token?grant_type=password",
        json={
            "email": email,
            "password": current_password,
        },
    )
    verification_response.raise_for_status()

    # Update the password, providing the current password too.
    update_response = client.put(
        "/auth/v1/user",
        json={
            "password": new_password,
            "current_password": current_password,
        },
        headers={
            "Authorization": f"Bearer {access_token}",
        },
    )
    update_response.raise_for_status()

    return update_response.json()


def delete_user_account(user_id, access_token):
    """
    Delete the user's feedback and permanently delete
    their Supabase authentication account.
    """

    # Delete feedback associated with the user.
    feedback_response = client.delete(
        "/rest/v1/feedback",
        params={
            "user_id": f"eq.{user_id}",
        },
        headers={
            "Authorization": f"Bearer {access_token}",
            "Prefer": "return=minimal",
        },
    )
    feedback_response.raise_for_status()

    # Read the service role key from the backend environment.
    service_role_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")

    if not service_role_key:
        raise RuntimeError(
            "SUPABASE_SERVICE_ROLE_KEY is missing. "
            "Add it to the backend .env file."
        )

    # Use the service role key only on the backend.
    with httpx.Client(
        base_url=SUPABASE_URL,
        timeout=20.0,
        headers={
            "apikey": service_role_key,
            "Authorization": f"Bearer {service_role_key}",
            "Content-Type": "application/json",
        },
    ) as admin_client:

        response = admin_client.delete(
            f"/auth/v1/admin/users/{user_id}"
        )

        response.raise_for_status()

        return (
            response.json()
            if response.content
            else {"deleted": True}
        )
