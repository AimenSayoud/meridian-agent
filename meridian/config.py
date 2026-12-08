"""Configuration for meridian-agent (LLM providers, retrieval mode, MLflow URI, guardrails)."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MERIDIAN_", env_file=".env", extra="ignore")

    llm_provider: str = "deterministic"  # deterministic | openai | ollama
    llm_model: str = "deterministic-router-v1"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = ""
    database_url: str = ""  # Optional PostgreSQL + pgvector DSN
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    max_agent_steps: int = 5
    live_external_tools: bool = False  # True queries live Planetary Computer STAC & OpenAlex
    cors_origins: str = "http://localhost:3000,http://localhost:5173"


settings = Settings()
