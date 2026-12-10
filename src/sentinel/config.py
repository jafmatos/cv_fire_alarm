from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def CLASS_NAMES(self) -> dict[int, str]:
        return {0: "Fogo", 1: "Fumaça", 2: "Nuvens", 3: "Sol"}

    @property
    def FIRE_CLASS_INDEX(self) -> int:
        return 0

    @property
    def SMOKE_CLASS_INDEX(self) -> int:
        return 1

    RELATIVE_WEIGHTS_PATH: str = Field(
        description="Caminho relativo ao diretório raíz até o arquivo de pesos do modelo em formato ONNX.",
    )

    @property
    def ROOT_DIR(self) -> Path:
        return Path(__file__).resolve().parents[2]

    @property
    def ONNX_MODEL_PATH(self) -> Path:
        return self.ROOT_DIR / self.RELATIVE_WEIGHTS_PATH

    RELATIVE_INFER_INPUT_DIR: str = Field(
        description="Caminho relativo ao diretório raíz até o diretório de entrada contendo arquivos de vídeo (mp4, avi, mov, mkv).",
    )

    RELATIVE_INFER_OUTPUT_DIR: str = Field(
        description="Caminho relativo ao diretório raíz em que os resultados das inferências de vídeo serão salvas.",
    )

    @property
    def INFER_INPUT_DIR(self) -> Path:
        return self.ROOT_DIR / self.RELATIVE_INFER_INPUT_DIR

    @property
    def INFER_OUTPUT_DIR(self) -> Path:
        return self.ROOT_DIR / self.RELATIVE_INFER_OUTPUT_DIR


    PREPROCESSING_FRAME_SIZE: int = Field(
        description="Tamanho para o redimensionamento dos frames antes do processamento pelo modelo.",
        gt=0,
        multiple_of=32,
    )

    PROCESSING_MINIMUM_CONFIDENCE: float = Field(
        description="Confiança mínima utilizada para calcular as máscaras de segmentação e supressão de caixas redundantes.",
        ge=0.0,
        le=1.0,
    )

    PROCESSING_MINIMUM_NMS_IOU: float = Field(
        description="Valor mínimo de IoU (Intersection over Union) para o NMS considerar que uma caixa é redundante.",
        ge=0.0,
        le=1.0,
    )

    MAX_PROCESSED_FPS: int = Field(
        description="Quantidade de frames que devem ser processados por segundo. Não é preciso que seja igual ao valor do dispositivo de origem. O programa lida com a limitação de frames.",
        gt=0,
        le=120,
    )

    SHOW: bool = Field(
        description="Define se o vídeo processado das câmeras deverá ser exibido em tela ou não.",
    )

    VIDEO_STREAM_URL: str = Field(
        description="URL em que o vídeo em tempo real é disponibilizado para consumo (HTTP, HTTPS, RTSP).",
        pattern=r"^(http|https|rtsp)://.+$",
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

    FIRE_MINIMUM_CONFIDENCE: float = Field(
        description="Confiança mínima para considerar detecções de fogo válidas.",
        ge=0.0,
        le=1.0,
    )

    FIRE_MINIMUM_COVERAGE: float = Field(
        description="Área de cobertura mínima para considerar detecções de fogo relevantes.",
        ge=0.0,
        le=1.0,
    )

    FIRE_DETECT_DEQUE_TIME_SECONDS_LEVEL_1: int = Field(
        description="Tempo de coleta em segundos de dados de detecções de fogo para o primeiro nível de detecção por presença.",
        gt=0,
    )

    @property
    def FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_1(self) -> int:
        return self.FIRE_DETECT_DEQUE_TIME_SECONDS_LEVEL_1 * self.MAX_PROCESSED_FPS

    FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_1: float = Field(
        description="Percentual mínimo de presença de fogo para o primeiro nível de detecção.",
        ge=0.0,
        le=1.0,
    )

    FIRE_DETECT_DEQUE_TIME_SECONDS_LEVEL_2: int = Field(
        description="Tempo de coleta em segundos de dados de detecções de fogo para o segundo nível de detecção por presença.",
        gt=0,
    )

    @property
    def FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_2(self) -> int:
        return self.FIRE_DETECT_DEQUE_TIME_SECONDS_LEVEL_2 * self.MAX_PROCESSED_FPS

    FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_2: float = Field(
        description="Percentual mínimo de presença de fogo para o segundo nível de detecção.",
        ge=0.0,
        le=1.0,
    )

    FIRE_DETECT_DEQUE_TIME_SECONDS_LEVEL_3: int = Field(
        description="Tempo de coleta em segundos de dados de detecções de fogo para o terceiro nível de detecção por presença.",
        gt=0,
    )

    @property
    def FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_3(self) -> int:
        return self.FIRE_DETECT_DEQUE_TIME_SECONDS_LEVEL_3 * self.MAX_PROCESSED_FPS

    FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_3: float = Field(
        description="Percentual mínimo de presença de fogo para o terceiro nível de detecção.",
        ge=0.0,
        le=1.0,
    )

    FIRE_UNDETECT_DEQUE_TIME_SECONDS: int = Field(
        description="Tempo de coleta em segundos de dados para considerar o fogo indetectado.",
        gt=0,
    )

    @property
    def FIRE_UNDETECT_DEQUE_MAX_LENGTH(self) -> int:
        return self.FIRE_UNDETECT_DEQUE_TIME_SECONDS * self.MAX_PROCESSED_FPS

    FIRE_UNDETECT_DEQUE_THRESHOLD: float = Field(
        description="Percentual máximo de presença de fogo para considerar o fogo indetectado.",
        ge=0.0,
        le=1.0,
    )

    SMOKE_TRACKER_LOST_TRACK_SECONDS: int = Field(
        description="Tempo de vida em segundos para que um rastreamento de fumaça sem detecções identificadas seja mantido.",
        ge=0,
    )

    @property
    def SMOKE_IOS_TRACKER_LOST_TRACK_BUFFER(self) -> int:
        return self.SMOKE_TRACKER_LOST_TRACK_SECONDS * self.MAX_PROCESSED_FPS

    SMOKE_TRACKER_ACTIVATION_CONFIDENCE: float = Field(
        description="Confiança mínima para um objeto de fumaça iniciar um rastreamento com um novo identificador.",
        ge=0.0,
        le=1.0,
    )

    SMOKE_TRACKER_MINIMUM_IOS: float = Field(
        description="IoS (Intersection over Smaller) mínimo para identificar uma detecção de fumaça como compatível com determinado identificador",
        ge=0.0,
        le=1.0,
    )

    SMOKE_TRACKER_MINIMUM_BOX_SIZE_FACTOR: float = Field(
        description="Relação mínima para identificar uma detecção de fumaça como compatível com determinado identificador",
        ge=0.0,
        le=1.0,
    )

    SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_1: Literal["absolute", "relative"] = Field(
        description="Modo de cálculo para o primeiro nível de filtro temporal por regressão linear de centróide vertical da fumaça. O valor \"absolute\" determina que o cálculo é baseado no crescimento bruto da métrica, enquanto \"relative\" determina que o cálculo é baseado no crescimento percentual da métrica a partir do valor inicial da sequência.",
    )

    SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_1: int = Field(
        description="Tempo de coleta em segundos de dados de detecções de fumaça para o primeiro nível de detecção por regressão linear de centróide vertical.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_1(self) -> int:
        return self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_1 * self.MAX_PROCESSED_FPS

    SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_1: float = Field(
        description="Percentual da altura do frame que o centróide vertical precisará aumentar para considerar o suposto incêndio como detectado no primeiro nível de detecção por regressão linear de centróide vertical.",
        ge=0.0,
        le=1.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_1(self) -> float:
        return self.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_1 / (
            self.MAX_PROCESSED_FPS * self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_1
        )

    SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_2: Literal["absolute", "relative"] = Field(
        description="Modo de cálculo para o segundo nível de filtro temporal por regressão linear de centróide vertical da fumaça. O valor \"absolute\" determina que o cálculo é baseado no crescimento bruto da métrica, enquanto \"relative\" determina que o cálculo é baseado no crescimento percentual da métrica a partir do valor inicial da sequência.",
    )

    SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_2: int = Field(
        description="Tempo de coleta em segundos de dados de detecções de fumaça para o segundo nível de detecção por regressão linear de centróide vertical.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_2(self) -> int:
        return self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_2 * self.MAX_PROCESSED_FPS

    SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_2: float = Field(
        description="Percentual da altura do frame que o centróide vertical precisará aumentar para considerar o suposto incêndio como detectado no segundo nível de detecção por regressão linear de centróide vertical.",
        ge=0.0,
        le=1.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_2(self) -> float:
        return self.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_2 / (
            self.MAX_PROCESSED_FPS * self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_2
        )

    SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_3: Literal["absolute", "relative"] = Field(
        description="Modo de cálculo para o terceiro nível de filtro temporal por regressão linear de centróide vertical da fumaça. O valor \"absolute\" determina que o cálculo é baseado no crescimento bruto da métrica, enquanto \"relative\" determina que o cálculo é baseado no crescimento percentual da métrica a partir do valor inicial da sequência.",
    )

    SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_3: int = Field(
        description="Tempo de coleta em segundos de dados de detecções de fumaça para o terceiro nível de detecção por regressão linear de centróide vertical.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_3(self) -> int:
        return self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_3 * self.MAX_PROCESSED_FPS

    SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_3: float = Field(
        description="Percentual da altura do frame que o centróide vertical precisará aumentar para considerar o suposto incêndio como detectado no terceiro nível de detecção por regressão linear de centróide vertical.",
        ge=0.0,
        le=1.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_3(self) -> float:
        return self.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_3 / (
            self.MAX_PROCESSED_FPS * self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_3
        )

    SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_1: Literal["absolute", "relative"] = Field(
        description="Modo de cálculo para o primeiro nível de filtro temporal por regressão linear de área de cobertura da fumaça. O valor \"absolute\" determina que o cálculo é baseado no crescimento bruto da métrica, enquanto \"relative\" determina que o cálculo é baseado no crescimento percentual da métrica a partir do valor inicial da sequência.",
    )

    SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_1: int = Field(
        description="Tempo de coleta em segundos de dados de detecções de fumaça para o primeiro nível de detecção por regressão linear de área de cobertura.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_1(self) -> int:
        return self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_1 * self.MAX_PROCESSED_FPS

    SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_1: float = Field(
        description="Percentual de aumento que a área de cobertura precisará ter para considerar o suposto incêndio como detectado no primeiro nível de detecção por regressão linear de área de cobertura.",
        ge=0.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_1(self) -> float:
        return self.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_1 / (
            self.MAX_PROCESSED_FPS * self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_1
        )

    SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_2: Literal["absolute", "relative"] = Field(
        description="Modo de cálculo para o segundo nível de filtro temporal por regressão linear de área de cobertura da fumaça. O valor \"absolute\" determina que o cálculo é baseado no crescimento bruto da métrica, enquanto \"relative\" determina que o cálculo é baseado no crescimento percentual da métrica a partir do valor inicial da sequência.",
    )

    SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_2: int = Field(
        description="Tempo de coleta em segundos de dados de detecções de fumaça para o segundo nível de detecção por regressão linear de área de cobertura.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_2(self) -> int:
        return self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_2 * self.MAX_PROCESSED_FPS

    SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_2: float = Field(
        description="Percentual de aumento que a área de cobertura precisará ter para considerar o suposto incêndio como detectado no segundo nível de detecção por regressão linear de área de cobertura.",
        ge=0.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_2(self) -> float:
        return self.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_2 / (
            self.MAX_PROCESSED_FPS * self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_2
        )

    SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_3: Literal["absolute", "relative"] = Field(
        description="Modo de cálculo para o terceiro nível de filtro temporal por regressão linear de área de cobertura da fumaça. O valor \"absolute\" determina que o cálculo é baseado no crescimento bruto da métrica, enquanto \"relative\" determina que o cálculo é baseado no crescimento percentual da métrica a partir do valor inicial da sequência.",
    )

    SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_3: int = Field(
        description="Tempo de coleta em segundos de dados de detecções de fumaça para o terceiro nível de detecção por regressão linear de área de cobertura.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_3(self) -> int:
        return self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_3 * self.MAX_PROCESSED_FPS

    SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_3: float = Field(
        description="Percentual de aumento que a área de cobertura precisará ter para considerar o suposto incêndio como detectado no terceiro nível de detecção por regressão linear de área de cobertura.",
        ge=0.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_3(self) -> float:
        return self.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_3 / (
            self.MAX_PROCESSED_FPS * self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_3
        )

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

    LOGS_MAX_AGE_DAYS: int = Field(
        description="Número máximo de dias pelos quais os logs textuais são mantidos em memória.",
        gt=0,
    )

    INCIDENTS_SAVE_DIR_NAME: str = Field(
        description="Nome do diretório de armazenamento de arquivos de vídeo de incendentes.",
    )

    @property
    def INCIDENTS_DIR(self) -> Path:
        return self.STORAGE_DIR / self.INCIDENTS_SAVE_DIR_NAME

    INCIDENTS_MAX_AGE_DAYS: int | None = Field(
        default=None,
        description="Número máximo de dias pelos quais os vídeos de incidentes serão mantidos em memória.",
        gt=0,
    )

    INCIDENTS_MAX_OCCURRENCES: int = Field(
        description="Número máximo de vídeos de incidentes que serão mantidos em memória.",
        gt=0,
    )

    INCIDENTS_FRAME_WIDTH: int = Field(
        description="Largura em pixels dos frames de vídeos de incidentes.",
        gt=0,
    )

    INCIDENTS_FRAME_HEIGHT: int = Field(
        description="Altura em pixels dos frames de vídeos de incidentes.",
        gt=0,
    )

    INCIDENTS_PRE_RECORD_TIME_SECONDS: int = Field(
        description="Tempo em segundos antes do momento de detecção que devem ser incluídos nos vídeos de incidentes.",
        ge=0,
    )

    @field_validator("*", mode="before")
    @classmethod
    def _empty_to_none(cls, value):
        return value
        # if not isinstance(value, str):
        #     return value

        # if value.strip():
        #     return value

        # return None

config = Config()

for attr in dir(config):
    if not attr.startswith("_"):
        globals()[attr] = getattr(config, attr)
