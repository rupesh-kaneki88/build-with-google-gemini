"""Shared configuration for the local API and its Vertex connection check."""

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[1]


class BudgetCaps(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cab_inr: PositiveInt = 1500
    meal_inr: PositiveInt = 3000
    per_head_inr: PositiveInt = 350


class CoordinatorProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    office_configured: bool = False
    office_name: str = ""
    office_location: str = "Koramangala"
    default_delivery_location: str = "Office"
    contact_phone: str = ""
    timezone: str = "Asia/Kolkata"
    office_hours: str = "12:00 PM–8:00 PM IST"
    approver_name: str = "Demo coordinator"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        str_strip_whitespace=True,
    )

    gcp_project_id: str = ""
    gcp_location: str = Field(default="asia-south1", min_length=1)
    live_model: str = Field(default="gemini-3.8-live", min_length=1)
    live_api_version: Optional[str] = None
    live_voice_name: str = Field(default="Puck", min_length=1)
    text_model: str = Field(default="gemini-3.8-flash", min_length=1)
    text_location: str = Field(default="global", min_length=1)
    tts_model: str = "gemini-3.8-flash-lite-tts"
    tts_location: str = "global"
    tts_voice_name: str = "en-in-concierge-3"
    tts_language_en: str = "en-IN"
    tts_language_hi: str = "hi-IN"
    google_application_credentials: str = ""
    live_routes_enabled: bool = False
    google_maps_api_key: str = ""
    default_city: str = "Bengaluru"
    budget_caps: BudgetCaps = Field(default_factory=BudgetCaps)
    dashboard_password: SecretStr = SecretStr("")
    sheet_id: str = ""
    sheets_service_account_email: str = ""
    ledger_path: Path = REPO_ROOT / "expenses.json"
    sessions_path: Path = REPO_ROOT / ".silky_sessions.json"
    use_database: bool = False
    db_path: Path = REPO_ROOT / "silky.db"
    firestore_enabled: bool = False
    firestore_required: bool = False
    firestore_database: str = "(default)"
    coordinator_profile: CoordinatorProfile = Field(default_factory=CoordinatorProfile)

    @property
    def cloud_ready_reason(self) -> Optional[str]:
        """Return None if credentials/config look present for live calls, else explain what is missing."""
        return None if self.gcp_project_id else "GCP_PROJECT_ID is not set."
