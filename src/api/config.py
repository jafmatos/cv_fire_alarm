from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    API_TITLE: str = Field(default="Sentinela", max_length=32,title="Título da API")
    API_DESCRIPTION: str = Field(default="", max_length=256, title="Descrição da API")
    API_VERSION: str = Field(default="0.0.1", max_length=32, title="Versão da API")
    API_DOCS_PATH: str = Field(default="/docs", max_length=32, title="Caminho para documentação")
    DEBUG: bool = Field(default=True)
    
    @property
    def CLASS_NAMES(self) -> dict[int, str]:
        return {0: "Fogo", 1: "Fumaça", 2: "Nuvens", 3: "Sol"}

    @property
    def FIRE_CLASS_INDEX(self) -> int:
        return 0

    @property
    def SMOKE_CLASS_INDEX(self) -> int:
        return 1

    @property
    def ROOT_DIR(self) -> Path:
        return Path(__file__).resolve().parents[2]

    @property
    def ONNX_MODEL_PATH(self) -> Path:
        return self.ROOT_DIR / self.RELATIVE_WEIGHTS_PATH

    RELATIVE_WEIGHTS_PATH: str = Field(
        description="Caminho relativo ao diretório raíz até o arquivo de pesos do modelo em formato ONNX.",
    )

    SHOW: bool = Field(
        description="Define se o vídeo processado das câmeras deverá ser exibido em tela ou não.",
    )

    SIREN_BASE_URL: str = Field(
        description="URL base do servidor web para comunicação com o microcontrolador do módulo da sirene.",
        pattern=r"^https?://.+$",
    )

    SIREN_ACTIVATE_PATH: str = Field(
        description="Endpoint de ativação da sirene.",
        min_length=1,
        pattern=r"^[a-zA-Z0-9_\-/]+$",
    )

    SIREN_DEACTIVATE_PATH: str = Field(
        description="Endpoint de desativação da sirene.",
        min_length=1,
        pattern=r"^[a-zA-Z0-9_\-/]+$",
    )

    @property
    def SIREN_ACTIVATE_URL(self) -> str:
        return (
            f"{self.SIREN_BASE_URL.rstrip('/')}/{self.SIREN_ACTIVATE_PATH.lstrip('/')}"
        )

    @property
    def SIREN_DEACTIVATE_URL(self) -> str:
        return f"{self.SIREN_BASE_URL.rstrip('/')}/{self.SIREN_DEACTIVATE_PATH.lstrip('/')}"

    RETRY_COUNT: int = Field(
        description="Número máximo de tentativas de reiniciar a execução do programa de monitoramento caso algum erro ocorra.",
        ge=-1,
    )

    RETRY_INTERVAL_SECONDS: float = Field(
        description="Intervalo em segundos entre as tentativas de reinício da execução do programa de monitoramento",
        ge=0,
    )

    RELATIVE_STORAGE_DIR: str = Field(
        description="Caminho relativo ao diretório raíz até o diretório base para armazenamento de artefatos de execução.",
    )

    @property
    def STORAGE_DIR(self) -> Path:
        return self.ROOT_DIR / self.RELATIVE_STORAGE_DIR

    LOGS_SAVE_DIR_NAME: str = Field(
        description="Nome do diretório de armazenamento de arquivos de texto de logs de execução dentro do diretório de artefatos.",
    )

    @property
    def LOGS_DIR(self) -> Path:
        return self.STORAGE_DIR / self.LOGS_SAVE_DIR_NAME

    INCIDENTS_SAVE_DIR_NAME: str = Field(
        description="Nome do diretório de armazenamento de arquivos de vídeo de incendentes.",
    )

    @property
    def INCIDENTS_DIR(self) -> Path:
        return self.STORAGE_DIR / self.INCIDENTS_SAVE_DIR_NAME

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
