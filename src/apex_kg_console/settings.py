"""Validated runtime configuration."""

from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Agent API configuration loaded from environment variables."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    env: Literal["local", "test", "production"] = "production"
    mock_auth: bool = False
    iap_audience: str = ""
    viewer_group: str = ""
    proposer_group: str = ""
    reviewer_group: str = ""
    firestore_collection: str = "threads"

    @model_validator(mode="after")
    def reject_unsafe_mock_auth(self) -> "Settings":
        if self.env != "local" and self.mock_auth:
            raise ValueError("MOCK_AUTH may be enabled only when ENV=local")
        return self
