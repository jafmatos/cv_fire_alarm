from typing import ClassVar, Literal

from pydantic import BaseModel, Field

from api.config import settings


class MonitoringSessionParametersSchema(BaseModel):
    CLASS_NAMES: ClassVar[dict[int, str]] = settings.CLASS_NAMES
    FIRE_CLASS_INDEX: ClassVar[int] = settings.FIRE_CLASS_INDEX
    SMOKE_CLASS_INDEX: ClassVar[int] = settings.SMOKE_CLASS_INDEX
    RELATIVE_WEIGHTS_PATH: ClassVar[str] = settings.RELATIVE_WEIGHTS_PATH
    ROOT_DIR: ClassVar[str] = settings.ROOT_DIR
    ONNX_MODEL_PATH: ClassVar[str] = settings.ONNX_MODEL_PATH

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

    SHOW: ClassVar[bool] = settings.SHOW

    VIDEO_STREAM_URL: str = Field(
        description="URL em que o vídeo em tempo real é disponibilizado para consumo (HTTP, HTTPS, RTSP).",
        pattern=r"^(http|https|rtsp)://.+$",
    )

    ACTIVATION_URL: str = Field(
        description="URL de requisição para webhook quando um .",
        pattern=r"^(http|https)://.+$",
    )

    DEACTIVATION_URL: str = Field(
        description="URL de requisição para webhook ao detectar incêndio.",
        pattern=r"^(http|https)://.+$",
    )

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
        description='Modo de cálculo para o primeiro nível de filtro temporal por regressão linear de centróide vertical da fumaça. O valor "absolute" determina que o cálculo é baseado no crescimento bruto da métrica, enquanto "relative" determina que o cálculo é baseado no crescimento percentual da métrica a partir do valor inicial da sequência.',
    )

    SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_1: int = Field(
        description="Tempo de coleta em segundos de dados de detecções de fumaça para o primeiro nível de detecção por regressão linear de centróide vertical.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_1(self) -> int:
        return (
            self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_1
            * self.MAX_PROCESSED_FPS
        )

    SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_1: float = Field(
        description="Percentual da altura do frame que o centróide vertical precisará aumentar para considerar o suposto incêndio como detectado no primeiro nível de detecção por regressão linear de centróide vertical.",
        ge=0.0,
        le=1.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_1(self) -> float:
        return self.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_1 / (
            self.MAX_PROCESSED_FPS
            * self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_1
        )

    SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_2: Literal["absolute", "relative"] = Field(
        description='Modo de cálculo para o segundo nível de filtro temporal por regressão linear de centróide vertical da fumaça. O valor "absolute" determina que o cálculo é baseado no crescimento bruto da métrica, enquanto "relative" determina que o cálculo é baseado no crescimento percentual da métrica a partir do valor inicial da sequência.',
    )

    SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_2: int = Field(
        description="Tempo de coleta em segundos de dados de detecções de fumaça para o segundo nível de detecção por regressão linear de centróide vertical.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_2(self) -> int:
        return (
            self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_2
            * self.MAX_PROCESSED_FPS
        )

    SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_2: float = Field(
        description="Percentual da altura do frame que o centróide vertical precisará aumentar para considerar o suposto incêndio como detectado no segundo nível de detecção por regressão linear de centróide vertical.",
        ge=0.0,
        le=1.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_2(self) -> float:
        return self.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_2 / (
            self.MAX_PROCESSED_FPS
            * self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_2
        )

    SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_3: Literal["absolute", "relative"] = Field(
        description='Modo de cálculo para o terceiro nível de filtro temporal por regressão linear de centróide vertical da fumaça. O valor "absolute" determina que o cálculo é baseado no crescimento bruto da métrica, enquanto "relative" determina que o cálculo é baseado no crescimento percentual da métrica a partir do valor inicial da sequência.',
    )

    SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_3: int = Field(
        description="Tempo de coleta em segundos de dados de detecções de fumaça para o terceiro nível de detecção por regressão linear de centróide vertical.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_3(self) -> int:
        return (
            self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_3
            * self.MAX_PROCESSED_FPS
        )

    SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_3: float = Field(
        description="Percentual da altura do frame que o centróide vertical precisará aumentar para considerar o suposto incêndio como detectado no terceiro nível de detecção por regressão linear de centróide vertical.",
        ge=0.0,
        le=1.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_3(self) -> float:
        return self.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_3 / (
            self.MAX_PROCESSED_FPS
            * self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_3
        )

    SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_1: Literal["absolute", "relative"] = Field(
        description='Modo de cálculo para o primeiro nível de filtro temporal por regressão linear de área de cobertura da fumaça. O valor "absolute" determina que o cálculo é baseado no crescimento bruto da métrica, enquanto "relative" determina que o cálculo é baseado no crescimento percentual da métrica a partir do valor inicial da sequência.',
    )

    SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_1: int = Field(
        description="Tempo de coleta em segundos de dados de detecções de fumaça para o primeiro nível de detecção por regressão linear de área de cobertura.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_1(self) -> int:
        return (
            self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_1
            * self.MAX_PROCESSED_FPS
        )

    SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_1: float = Field(
        description="Percentual de aumento que a área de cobertura precisará ter para considerar o suposto incêndio como detectado no primeiro nível de detecção por regressão linear de área de cobertura.",
        ge=0.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_1(self) -> float:
        return self.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_1 / (
            self.MAX_PROCESSED_FPS
            * self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_1
        )

    SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_2: Literal["absolute", "relative"] = Field(
        description='Modo de cálculo para o segundo nível de filtro temporal por regressão linear de área de cobertura da fumaça. O valor "absolute" determina que o cálculo é baseado no crescimento bruto da métrica, enquanto "relative" determina que o cálculo é baseado no crescimento percentual da métrica a partir do valor inicial da sequência.',
    )

    SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_2: int = Field(
        description="Tempo de coleta em segundos de dados de detecções de fumaça para o segundo nível de detecção por regressão linear de área de cobertura.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_2(self) -> int:
        return (
            self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_2
            * self.MAX_PROCESSED_FPS
        )

    SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_2: float = Field(
        description="Percentual de aumento que a área de cobertura precisará ter para considerar o suposto incêndio como detectado no segundo nível de detecção por regressão linear de área de cobertura.",
        ge=0.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_2(self) -> float:
        return self.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_2 / (
            self.MAX_PROCESSED_FPS
            * self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_2
        )

    SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_3: Literal["absolute", "relative"] = Field(
        description='Modo de cálculo para o terceiro nível de filtro temporal por regressão linear de área de cobertura da fumaça. O valor "absolute" determina que o cálculo é baseado no crescimento bruto da métrica, enquanto "relative" determina que o cálculo é baseado no crescimento percentual da métrica a partir do valor inicial da sequência.',
    )

    SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_3: int = Field(
        description="Tempo de coleta em segundos de dados de detecções de fumaça para o terceiro nível de detecção por regressão linear de área de cobertura.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_3(self) -> int:
        return (
            self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_3
            * self.MAX_PROCESSED_FPS
        )

    SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_3: float = Field(
        description="Percentual de aumento que a área de cobertura precisará ter para considerar o suposto incêndio como detectado no terceiro nível de detecção por regressão linear de área de cobertura.",
        ge=0.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_3(self) -> float:
        return self.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_3 / (
            self.MAX_PROCESSED_FPS
            * self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_3
        )

    RETRY_COUNT: int = Field(
        description="Número máximo de tentativas de reiniciar a execução do programa de monitoramento caso algum erro ocorra.",
        ge=-1,
    )

    RETRY_INTERVAL_SECONDS: float = Field(
        description="Intervalo em segundos entre as tentativas de reinício da execução do programa de monitoramento",
        ge=0,
    )

    RELATIVE_STORAGE_DIR: ClassVar[str] = settings.RELATIVE_STORAGE_DIR
    STORAGE_DIR: ClassVar[str] = settings.STORAGE_DIR
    LOGS_SAVE_DIR_NAME: ClassVar[str] = settings.LOGS_SAVE_DIR_NAME
    LOGS_DIR: ClassVar[str] = settings.LOGS_DIR
    LOGS_FILE_EXTENSION: ClassVar[str] = settings.LOGS_FILE_EXTENSION

    LOGS_MAX_AGE_DAYS: int = Field(
        description="Número máximo de dias pelos quais os logs textuais são mantidos em memória.",
        gt=0,
    )

    INCIDENTS_SAVE_DIR_NAME: ClassVar[str] = settings.INCIDENTS_SAVE_DIR_NAME
    INCIDENTS_DIR: ClassVar[str] = settings.INCIDENTS_DIR
    INCIDENTS_FILE_EXTENSION: ClassVar[str] = settings.INCIDENTS_FILE_EXTENSION
    INCIDENTS_VIDEO_CODEC: ClassVar[str] = settings.INCIDENTS_VIDEO_CODEC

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

    THREAD_POOL_EXECUTOR_MAX_WORKERS: ClassVar[int] = (
        settings.THREAD_POOL_EXECUTOR_MAX_WORKERS
    )
    
    ACTIVATOR_HTTP_REQUEST_TIMEOUT: ClassVar[float] = settings.ACTIVATOR_HTTP_REQUEST_TIMEOUT
    FRAME_PROCESS_TIME_INTERVAL_SECONDS: ClassVar[int] = settings.FRAME_PROCESS_TIME_INTERVAL_SECONDS

    @property
    def FRAME_PROCESS_TIME_DEQUE_MAX_LENGTH(self) -> int:
        return self.MAX_PROCESSED_FPS * self.FRAME_PROCESS_TIME_INTERVAL_SECONDS
        