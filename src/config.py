from functools import lru_cache
from pathlib import Path
from urllib.parse import quote_plus

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


class DataConfig(BaseModel):
    raw_path: str
    target_col: str
    time_col: str
    sample_frac: float = Field(gt=0.0, le=1.0)
    random_state: int

    def resolve_raw_path(self, root: Path = PROJECT_ROOT) -> Path:
        path = Path(self.raw_path)
        return path if path.is_absolute() else root / path


class SplitConfig(BaseModel):
    train_months: list[int]
    val_months: list[int]
    test_months: list[int]
    prod_months: list[int]

    @property
    def all_months(self) -> list[int]:
        return sorted(
            set(self.train_months + self.val_months + self.test_months + self.prod_months)
        )


class TrainingConfig(BaseModel):
    max_fpr: float = Field(gt=0.0, lt=1.0)
    mlflow_tracking_uri: str
    experiment_name: str


class MonitoringConfig(BaseModel):
    drift_share_threshold: float = Field(gt=0.0, le=1.0)


class EnvSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=DEFAULT_ENV_PATH,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str
    postgres_password: str
    postgres_db: str
    mlflow_tracking_uri: str | None = None


class Settings(BaseModel):
    data: DataConfig
    split: SplitConfig
    training: TrainingConfig
    monitoring: MonitoringConfig
    env: EnvSettings

    @property
    def psycopg_url(self) -> str:
        user = quote_plus(self.env.postgres_user)
        password = quote_plus(self.env.postgres_password)
        return (
            f"postgresql://{user}:{password}"
            f"@{self.env.postgres_host}:{self.env.postgres_port}/{self.env.postgres_db}"
        )

    @property
    def sqlalchemy_url(self) -> str:
        user = quote_plus(self.env.postgres_user)
        password = quote_plus(self.env.postgres_password)
        return (
            f"postgresql+psycopg://{user}:{password}"
            f"@{self.env.postgres_host}:{self.env.postgres_port}/{self.env.postgres_db}"
        )

    @property
    def mlflow_tracking_uri(self) -> str:
        return self.env.mlflow_tracking_uri or self.training.mlflow_tracking_uri

    @property
    def effective_mlflow_tracking_uri(self) -> str:
        return self.mlflow_tracking_uri


@lru_cache(maxsize=4)
def get_settings(config_path: str | Path = DEFAULT_CONFIG_PATH) -> Settings:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    with path.open("r", encoding="utf-8") as fh:
        raw_yaml = yaml.safe_load(fh)

    env = EnvSettings()
    return Settings(
        data=DataConfig(**raw_yaml["data"]),
        split=SplitConfig(**raw_yaml["split"]),
        training=TrainingConfig(**raw_yaml["training"]),
        monitoring=MonitoringConfig(**raw_yaml["monitoring"]),
        env=env,
    )
