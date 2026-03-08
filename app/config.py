from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Device configuration
    DEVICE: str = "gpu"

    # PP-StructureV3 pipeline toggles
    USE_DOC_ORIENTATION_CLASSIFY: bool = True
    USE_DOC_UNWARPING: bool = True
    USE_TABLE_RECOGNITION: bool = True
    USE_FORMULA_RECOGNITION: bool = True
    USE_CHART_RECOGNITION: bool = True
    USE_SEAL_RECOGNITION: bool = False
    USE_TEXTLINE_ORIENTATION: bool = False

    # Model selection
    LAYOUT_MODEL: str = "PP-DocLayout-L"
    TEXT_DET_MODEL: str = "PP-OCRv5_server_det"
    TEXT_REC_MODEL: str = "PP-OCRv5_server_rec"

    # Server settings
    MAX_UPLOAD_SIZE_MB: int = 100
    WORKERS: int = 1
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
