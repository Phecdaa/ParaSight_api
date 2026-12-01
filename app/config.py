from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "ParaSight Malaria Detection API"
    app_version: str = "0.4.0"

    model_path: Path = BASE_DIR / "models" / "malaria_model.keras"
    yolo_model_path: Path = BASE_DIR / "models" / "malaria_yolo.tflite"
    last_conv_layer_name: str = "out_relu"
    gradcam_alpha: float = 0.4

    threshold: float = 0.5
    max_upload_mb: int = 5
    input_size: int = 224

    # smear mode (multi-cell YOLOv8n + fallback Watershed)
    yolo_conf_threshold: float = Field(0.25, ge=0.05, le=0.95)
    yolo_para_conf_threshold: float = Field(0.16, ge=0.05, le=0.95)
    yolo_iou_threshold: float = Field(0.45, ge=0.10, le=0.90)
    max_smear_cells: int = Field(120, ge=1, le=500)
    smear_max_side: int = Field(1024, ge=320)
    smear_batch_size: int = Field(16, ge=1, le=128)
    smear_gradcam_max_cells: int = Field(8, ge=0, le=100)
    smear_min_area_frac: float = 0.00015
    smear_max_area_frac: float = 0.15
    smear_max_aspect_ratio: float = 1.48
    smear_crop_padding: float = 0.0
    smear_min_contrast: float = 6.0
    smear_crop_background: Literal["black", "bg", "keep"] = "black"

    allowed_origins: str = "http://localhost:3000,http://localhost:5173,https://para-sight-web.vercel.app"
    allow_origin_regex: Optional[str] = r"^https://.*\.vercel\.app$"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def allowed_origins_list(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
