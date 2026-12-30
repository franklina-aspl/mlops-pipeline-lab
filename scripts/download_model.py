import hashlib
import json
import os
import time

import requests
import yaml
from google.auth.transport.requests import AuthorizedSession
from google.oauth2 import service_account

MAX_RETRIES = 3
CHUNK_SIZE = 1024 * 1024  # 1 MB
PROGRESS_INTERVAL_MB = 100


def download_with_verification(session, url, expected_hash):
    """Stream the model archive to disk with retries and verify its SHA-256."""
    for attempt in range(1, MAX_RETRIES + 1):
        checksum = hashlib.sha256()
        downloaded_bytes = 0
        next_log_mb = PROGRESS_INTERVAL_MB

        try:
            with session.get(
                url,
                params={"alt": "media", "supportsAllDrives": "true"},
                stream=True,
                timeout=(30, 120),
            ) as response:
                response.raise_for_status()
                with open("downloaded-model.zip.tmp", "wb") as file:
                    for chunk in response.iter_content(CHUNK_SIZE):
                        if chunk:
                            file.write(chunk)
                            checksum.update(chunk)
                            downloaded_bytes += len(chunk)
                            downloaded_mb = downloaded_bytes // (1024 * 1024)
                            if downloaded_mb >= next_log_mb:
                                print(f"Downloaded {downloaded_mb} MB...")
                                next_log_mb += PROGRESS_INTERVAL_MB
            break
        except requests.RequestException as exc:
            if os.path.exists("downloaded-model.zip.tmp"):
                os.remove("downloaded-model.zip.tmp")
            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"Download failed after {MAX_RETRIES} attempts: {exc}"
                ) from exc
            wait_seconds = attempt * 5
            print(f"Attempt {attempt} failed ({exc}); retrying in {wait_seconds}s...")
            time.sleep(wait_seconds)

    actual_hash = checksum.hexdigest()
    if actual_hash != expected_hash:
        os.remove("downloaded-model.zip.tmp")
        raise RuntimeError(
            f"Checksum mismatch! expected={expected_hash}, actual={actual_hash}"
        )

    os.replace("downloaded-model.zip.tmp", "downloaded-model.zip")


# Load model configuration
with open("deploy/model.lock", encoding="utf-8") as file:
    config = yaml.safe_load(file)

# Authenticate
credentials = service_account.Credentials.from_service_account_info(
    json.loads(os.environ["GOOGLE_DRIVE_CREDENTIALS"]),
    scopes=["https://www.googleapis.com/auth/drive.readonly"],
)
session = AuthorizedSession(credentials)

file_id = config["drive_file_id"]
expected_hash = config["checksum_sha256"].lower()
url = f"https://www.googleapis.com/drive/v3/files/{file_id}"

print("Downloading model:", config["model_name"], config["model_version"])
download_with_verification(session, url, expected_hash)

print("Authentication successful")
print("Download successful")
print("Checksum verification successful")
