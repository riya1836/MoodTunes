from src.database import client
import httpx

try:
    response = client.get("/auth/v1/settings")

    response.raise_for_status()

    print("Supabase connection successful!")
    print("HTTP Status:", response.status_code)
    print("Supabase Auth API is responding.")

except httpx.HTTPError as error:
    print("Supabase connection failed.")
    print("Error:", error)

finally:
    client.close()