"""Shared Google Gen AI client factory for Vertex AI Live sessions."""

from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types
from google.oauth2 import service_account

from backend.config import Settings

_CLOUD_SCOPES = ("https://www.googleapis.com/auth/cloud-platform",)


def build_genai_client(
    settings: Settings, *, location: Optional[str] = None, api_version: Optional[str] = None
) -> genai.Client:
    """Create a configured `google.genai.Client` from `Settings`."""
    http_options: Optional[types.HttpOptions] = None
    version = api_version or settings.live_api_version
    if version:
        http_options = types.HttpOptions(api_version=version)
    if not settings.gcp_project_id:
        raise ValueError("GCP_PROJECT_ID is required for Vertex AI.")

    credentials = None
    if settings.google_application_credentials:
        cred_path = Path(settings.google_application_credentials).expanduser()
        if not cred_path.is_file():
            raise FileNotFoundError(
                f"GOOGLE_APPLICATION_CREDENTIALS file not found: {cred_path}"
            )
        credentials = service_account.Credentials.from_service_account_file(
            str(cred_path), scopes=_CLOUD_SCOPES
        )

    return genai.Client(
        vertexai=True,
        project=settings.gcp_project_id,
        location=location or settings.gcp_location,
        credentials=credentials,
        http_options=http_options,
    )
