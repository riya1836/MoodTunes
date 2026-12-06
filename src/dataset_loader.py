
import hashlib
import os
from pathlib import Path

import httpx


DATASET_URL = (
    "https://huggingface.co/datasets/"
    "vancenceho/spotify-tracks-clean/"
    "resolve/81effaa/spotify_tracks_cleaned.csv"
)

EXPECTED_SHA256 = (
    "C8CC4AFEE70337423ABE9031D424B9E242E8C19126A9A640555F385787C84C2D"
)


def calculate_sha256(file_path: Path) -> str:
    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest().upper()


def ensure_dataset_available(dataset_path: Path) -> None:
    dataset_path = Path(dataset_path)
    dataset_path.parent.mkdir(parents=True, exist_ok=True)

    # Reuse the existing dataset only if its hash is correct.
    if dataset_path.exists():
        actual_hash = calculate_sha256(dataset_path)

        if actual_hash == EXPECTED_SHA256:
            print("Dataset already exists and hash is verified.")
            return

        raise RuntimeError(
            "Existing dataset failed SHA-256 verification. "
            "The file was not overwritten."
        )

    temporary_path = dataset_path.with_suffix(
        dataset_path.suffix + ".download"
    )

    print("Dataset not found. Downloading from Hugging Face...")

    try:
        sha256 = hashlib.sha256()

        with httpx.stream(
            "GET",
            DATASET_URL,
            follow_redirects=True,
            timeout=httpx.Timeout(120.0, connect=20.0),
        ) as response:
            response.raise_for_status()

            with temporary_path.open("wb") as file:
                for chunk in response.iter_bytes(1024 * 1024):
                    if chunk:
                        file.write(chunk)
                        sha256.update(chunk)

        actual_hash = sha256.hexdigest().upper()

        if actual_hash != EXPECTED_SHA256:
            raise RuntimeError(
                "Downloaded dataset failed SHA-256 verification. "
                f"Expected: {EXPECTED_SHA256}, "
                f"Received: {actual_hash}"
            )

        os.replace(temporary_path, dataset_path)

        print("Dataset downloaded and SHA-256 verified.")

    finally:
        if temporary_path.exists():
            temporary_path.unlink()
