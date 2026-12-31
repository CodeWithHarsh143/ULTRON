from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    API_KEY: str
    BASEURL: str
    MODEL: str
    DEBUG: str
    EMBED_MODEL: str
    KB_FOLDER: str
    VECTOR_STORE_FILE: str
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


settings = Settings()
