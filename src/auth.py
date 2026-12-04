
from src.database import client


def register_user(email, password):
    """
    Register a new user using Supabase Auth.
    """

    response = client.post(
        "/auth/v1/signup",
        json={
            "email": email,
            "password": password
        }
    )

    response.raise_for_status()

    print("Supabase signup response:", response.json())

    return response.json()


def login_user(email, password):
    """
    Authenticate an existing user using Supabase Auth.
    """

    response = client.post(
        "/auth/v1/token?grant_type=password",
        json={
            "email": email,
            "password": password
        }
    )

    response.raise_for_status()

    return response.json()
