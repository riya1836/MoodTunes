import os
import httpx
from dotenv import load_dotenv

# Load environment variables from the project root
load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

# Validate configuration
if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError(
        "Supabase URL or API key is missing. Check your .env file."
    )

# Configure request headers
HEADERS = {
    "apikey": SUPABASE_KEY,
    "Content-Type": "application/json"
}

# Create an HTTP client
client = httpx.Client(
    base_url=SUPABASE_URL,
    headers=HEADERS,
    timeout=15.0
)