
import hashlib
from pathlib import Path

import pytest

from src import dataset_loader


def get_hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest().upper()


class MockResponse:
    def __init__(self, content: bytes):
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def raise_for_status(self):
        pass

    def iter_bytes(self, chunk_size):
        yield self.content


def test_existing_dataset_with_correct_hash(tmp_path, monkeypatch):
    dataset_content = b"valid dataset content"
    dataset_path = tmp_path / "spotify_tracks_cleaned.csv"

    dataset_path.write_bytes(dataset_content)

    monkeypatch.setattr(
        dataset_loader,
        "EXPECTED_SHA256",
        get_hash(dataset_content),
    )

    dataset_loader.ensure_dataset_available(dataset_path)

    assert dataset_path.exists()
    assert dataset_path.read_bytes() == dataset_content


def test_existing_dataset_with_incorrect_hash(tmp_path, monkeypatch):
    dataset_content = b"incorrect dataset content"
    dataset_path = tmp_path / "spotify_tracks_cleaned.csv"

    dataset_path.write_bytes(dataset_content)

    monkeypatch.setattr(
        dataset_loader,
        "EXPECTED_SHA256",
        "INVALID_HASH",
    )

    with pytest.raises(RuntimeError, match="Existing dataset failed"):
        dataset_loader.ensure_dataset_available(dataset_path)

    # The original file must not be overwritten.
    assert dataset_path.read_bytes() == dataset_content


def test_successful_dataset_download(tmp_path, monkeypatch):
    dataset_content = b"downloaded dataset content"
    dataset_path = tmp_path / "spotify_tracks_cleaned.csv"

    monkeypatch.setattr(
        dataset_loader,
        "EXPECTED_SHA256",
        get_hash(dataset_content),
    )

    monkeypatch.setattr(
        dataset_loader.httpx,
        "stream",
        lambda *args, **kwargs: MockResponse(dataset_content),
    )

    dataset_loader.ensure_dataset_available(dataset_path)

    assert dataset_path.exists()
    assert dataset_path.read_bytes() == dataset_content
    assert not dataset_path.with_suffix(".csv.download").exists()


def test_failed_download_cleans_temporary_file(tmp_path, monkeypatch):
    dataset_content = b"incorrect downloaded content"
    dataset_path = tmp_path / "spotify_tracks_cleaned.csv"

    monkeypatch.setattr(
        dataset_loader,
        "EXPECTED_SHA256",
        "INVALID_HASH",
    )

    monkeypatch.setattr(
        dataset_loader.httpx,
        "stream",
        lambda *args, **kwargs: MockResponse(dataset_content),
    )

    with pytest.raises(RuntimeError, match="Downloaded dataset failed"):
        dataset_loader.ensure_dataset_available(dataset_path)

    assert not dataset_path.exists()
    assert not dataset_path.with_suffix(".csv.download").exists()
