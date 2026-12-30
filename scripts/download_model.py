import hashlib
import json
import os

import yaml
from google.auth.transport.requests import AuthorizedSession
from google.oauth2 import service_account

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

print("Downloading model:", config["model_version"])

checksum = hashlib.sha256()

with session.get(
    url,
    params={"alt": "media", "supportsAllDrives": "true"},
    stream=True,
    timeout=(30, 120),
) as response:
    response.raise_for_status()
    with open("downloaded-model.zip.tmp", "wb") as file:
        for chunk in response.iter_content(1024 * 1024):
            if chunk:
                file.write(chunk)
                checksum.update(chunk)

actual_hash = checksum.hexdigest()
if actual_hash != expected_hash:
    os.remove("downloaded-model.zip.tmp")
    raise RuntimeError("Checksum mismatch!")

os.replace("downloaded-model.zip.tmp", "downloaded-model.zip")

print("Authentication successful")
print("Download successful")
print("Checksum verification successful")
