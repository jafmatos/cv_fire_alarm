from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    RELATIVE_INFER_INPUT_DIR: str = Field(
        title="Diretório Relativo de Entrada para Inferência",
        description="Caminho relativo a partir da raiz do projeto para a pasta contendo os vídeos de teste para processamento em lote.",
    )
    RELATIVE_INFER_OUTPUT_DIR: str = Field(
        title="Diretório Relativo de Saída para Inferência",
        description="Caminho relativo a partir da raiz do projeto para gravação dos vídeos anotados gerados pelo motor de inferência.",
    )

    @property
    def ROOT_DIR(self) -> Path:
        return Path(__file__).resolve().parents[3]

    @property
    def ONNX_MODEL_PATH(self) -> Path:
        return self.ROOT_DIR / "runs" / "fire_alarm_v4" / "weights" / "best.onnx"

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
    def INFER_INPUT_DIR(self) -> Path:
        return self.ROOT_DIR / self.RELATIVE_INFER_INPUT_DIR

    @property
    def INFER_OUTPUT_DIR(self) -> Path:
        return self.ROOT_DIR / self.RELATIVE_INFER_OUTPUT_DIR

    PREPROCESSING_FRAME_SIZE: int = Field(
        title="Dimensão dos Quadros em Pré-processamento",
        description="Resolução quadrada (largura e altura em pixels) para a qual os quadros são redimensionados antes da inferência no modelo YOLO. Deve ser múltiplo de 32.",
        gt=0,
        multiple_of=32,
    )
    PROCESSING_MINIMUM_CONFIDENCE: float = Field(
        title="Confiança Mínima Global para Detecção",
        description="Score mínimo de confiança para aceitação inicial de uma predição gerada pela rede neural antes da supressão não-máxima.",
        ge=0.0,
        le=1.0,
    )
    PROCESSING_MINIMUM_NMS_IOU: float = Field(
        title="Limiar de IoU na Supressão Não-Máxima (NMS)",
        description="Limiar de Interseção sobre União (IoU) usado pelo algoritmo NMS para filtrar detecções sobrepostas e redundantes do mesmo objeto.",
        ge=0.0,
        le=1.0,
    )

    VIDEO_STREAM_URL: str = Field(
        title="URL do Fluxo de Vídeo em Tempo Real",
        description="Endereço de rede (HTTP, HTTPS ou RTSP) para captura contínua do fluxo de vídeo da câmera ou microcontrolador (ex: ESP32-CAM).",
        pattern=r"^(http|https|rtsp)://.+$",
    )

    @property
    def VIDEO_SOURCE(self) -> str:
        return self.VIDEO_STREAM_URL

    SIREN_BASE_URL: str = Field(
        title="URL Base do Atuador da Sirene",
        description="Endereço base HTTP/HTTPS do dispositivo microcontrolador responsável pelo acionamento do alarme ou sirene física.",
        pattern=r"^https?://.+$",
    )
    SIREN_ACTIVATE_PATH: str = Field(
        title="Caminho de Rota para Ativação do Atuador",
        description="Endpoint relativo da API HTTP no atuador para ligar a sirene física.",
        min_length=1,
        pattern=r"^[a-zA-Z0-9_\-/]+$",
    )
    SIREN_DEACTIVATE_PATH: str = Field(
        title="Caminho de Rota para Desativação do Atuador",
        description="Endpoint relativo da API HTTP no atuador para desligar a sirene física.",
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

    MAX_PROCESSED_FPS: int = Field(
        title="Taxa Máxima de Quadros Processados por Segundo (FPS)",
        description="Cadência máxima de amostragem e inferência do sistema de visão computacional, servindo como base temporal para o tamanho dos deques.",
        gt=0,
        le=120,
    )

    FIRE_MINIMUM_CONFIDENCE: float = Field(
        title="Confiança Mínima para Detecção de Fogo",
        description="Limiar de probabilidade exigido especificamente para validação das detecções da classe Fogo.",
        ge=0.0,
        le=1.0,
    )

    FIRE_DETECT_DEQUE_TIME_SECONDS_LEVEL_1: int = Field(
        title="Tempo de Janela do Nível 1 de Ativação por Fogo (Segundos)",
        description="Duração da janela temporal do primeiro degrau de ativação (resposta rápida para fogo com alta persistência).",
        gt=0,
    )

    @property
    def FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_1(self) -> int:
        return self.FIRE_DETECT_DEQUE_TIME_SECONDS_LEVEL_1 * self.MAX_PROCESSED_FPS

    FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_1: float = Field(
        title="Limiar Mínimo de Presença do Nível 1 de Ativação por Fogo",
        description="Fração mínima de quadros contendo fogo na janela de Nível 1 exigida para acionamento do alarme (0.0 a 1.0).",
        ge=0.0,
        le=1.0,
    )

    FIRE_DETECT_DEQUE_TIME_SECONDS_LEVEL_2: int = Field(
        title="Tempo de Janela do Nível 2 de Ativação por Fogo (Segundos)",
        description="Duração da janela temporal do segundo degrau de ativação para detecção de fogo.",
        gt=0,
    )

    @property
    def FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_2(self) -> int:
        return self.FIRE_DETECT_DEQUE_TIME_SECONDS_LEVEL_2 * self.MAX_PROCESSED_FPS

    FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_2: float = Field(
        title="Limiar Mínimo de Presença do Nível 2 de Ativação por Fogo",
        description="Fração mínima de quadros contendo fogo na janela de Nível 2 exigida para acionamento do alarme.",
        ge=0.0,
        le=1.0,
    )

    FIRE_DETECT_DEQUE_TIME_SECONDS_LEVEL_3: int = Field(
        title="Tempo de Janela do Nível 3 de Ativação por Fogo (Segundos)",
        description="Duração da janela temporal do terceiro degrau de ativação para queimas lentas e persistentes.",
        gt=0,
    )

    @property
    def FIRE_DETECT_DEQUE_MAX_LENGTH_LEVEL_3(self) -> int:
        return self.FIRE_DETECT_DEQUE_TIME_SECONDS_LEVEL_3 * self.MAX_PROCESSED_FPS

    FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_3: float = Field(
        title="Limiar Mínimo de Presença do Nível 3 de Ativação por Fogo",
        description="Fração mínima de quadros contendo fogo na janela de Nível 3 exigida para acionamento do alarme.",
        ge=0.0,
        le=1.0,
    )

    FIRE_UNDETECT_DEQUE_TIME_SECONDS: int = Field(
        title="Tempo de Janela para Desativação por Fogo (Segundos)",
        description="Duração da janela temporal de observação contínua exigida para confirmar a ausência ou extinção do fogo.",
        gt=0,
    )

    @property
    def FIRE_UNDETECT_DEQUE_MAX_LENGTH(self) -> int:
        return self.FIRE_UNDETECT_DEQUE_TIME_SECONDS * self.MAX_PROCESSED_FPS

    FIRE_UNDETECT_DEQUE_THRESHOLD: float = Field(
        title="Limiar Residual Máximo de Presença para Desativação por Fogo",
        description="Proporção residual máxima permitida de quadros com fogo na janela de desativação para desligar a sirene.",
        ge=0.0,
        le=1.0,
    )

    FIRE_MINIMUM_COVERAGE: float = Field(
        title="Cobertura Mínima da Máscara de Fogo",
        description="Área mínima da máscara de fogo em relação à área total do quadro (0.0 a 1.0) para filtrar detecções insignificantes ou ruídos.",
        ge=0.0,
        le=1.0,
    )

    SMOKE_MINIMUM_COVERAGE: float = Field(
        title="Cobertura Mínima da Máscara de Fumaça",
        description="Área mínima da máscara de fumaça em relação à área total do quadro (0.0 a 1.0) para consideração na análise temporal.",
        ge=0.0,
        le=1.0,
    )

    SMOKE_BYTE_TRACKER_MINIMUM_CONSECUTIVE_FRAMES: int = Field(
        title="Quadros Consecutivos para Ativação de Trilha no ByteTracker",
        description="Número mínimo de quadros sequenciais em que um objeto de fumaça deve ser detectado para que uma nova trilha receba um ID confirmado.",
        ge=0,
    )

    SMOKE_BYTE_TRACKER_LOST_TRACK_SECONDS: int = Field(
        title="Tempo de Retenção de Trilha Perdida no ByteTracker (Segundos)",
        description="Duração máxima em segundos que o rastreador preserva o ID de uma fumaça quando ela sofre oclusão ou perda momentânea de detecção antes de descartá-la.",
        ge=0,
    )

    SMOKE_BYTE_TRACKER_HIGH_CONFIDENCE_THRESHOLD: float = Field(
        title="Limiar de Alta Confiança para Associação no ByteTracker",
        description="Score mínimo de confiança para que uma detecção de fumaça seja associada no primeiro passo de casamento (associações prioritárias de alta confiabilidade).",
        ge=0.0,
        le=1.0,
    )

    SMOKE_BYTE_TRACKER_MINIMUM_IOU_THRESHOLD: float = Field(
        title="Limiar Mínimo de IoU para Casamento no ByteTracker",
        description="Limiar de sobreposição espacial (IoU) mínimo exigido para casar detecções entre quadros consecutivos na mesma trilha.",
        ge=0.0,
        le=1.0,
    )

    SMOKE_BYTE_TRACKER_TRACK_ACTIVATION_THRESHOLD: float = Field(
        title="Limiar de Confiança Mínimo para Iniciar Trilha no ByteTracker",
        description="Score de confiança mínimo exigido para criar uma nova hipótese de rastreamento de fumaça.",
        ge=0.0,
        le=1.0,
    )

    @property
    def SMOKE_BYTE_TRACKER_LOST_TRACK_BUFFER(self) -> int:
        return self.SMOKE_BYTE_TRACKER_LOST_TRACK_SECONDS * self.MAX_PROCESSED_FPS

    SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_1: Literal["absolute", "relative"] = Field(
        title="Modo de Cálculo do Nível 1 de Ativação por Centróide de Fumaça",
        description="Modo de cálculo da variação do centróide vertical na janela do Nível 1: 'absolute' para deslocamento percentual absoluto em relação à altura do quadro (ex: 0.125 = 12.5% da altura) ou 'relative' para expansão proporcional relativa.",
    )

    SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_1: int = Field(
        title="Tempo de Janela do Nível 1 de Ativação por Centróide de Fumaça (Segundos)",
        description="Duração da janela temporal do degrau 1 para cálculo da regressão linear da subida do centróide vertical de fumaça (resposta rápida).",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_1(self) -> int:
        return self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_1 * self.MAX_PROCESSED_FPS

    SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_1: float = Field(
        title="Deslocamento Mínimo do Centróide no Nível 1 de Fumaça",
        description="Deslocamento vertical normalizado acumulado exigido do centróide de fumaça na janela do Nível 1 (0.0 a 1.0 em relação à altura da imagem).",
        ge=0.0,
        le=1.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_1(self) -> float:
        return self.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_1 / (
            self.MAX_PROCESSED_FPS * self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_1
        )

    SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_2: Literal["absolute", "relative"] = Field(
        title="Modo de Cálculo do Nível 2 de Ativação por Centróide de Fumaça",
        description="Modo de cálculo da variação do centróide vertical na janela do Nível 2: 'absolute' para deslocamento percentual absoluto em relação à altura do quadro ou 'relative' para expansão proporcional relativa.",
    )

    SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_2: int = Field(
        title="Tempo de Janela do Nível 2 de Ativação por Centróide de Fumaça (Segundos)",
        description="Duração da janela temporal do degrau 2 para subida moderada do centróide de fumaça.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_2(self) -> int:
        return self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_2 * self.MAX_PROCESSED_FPS

    SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_2: float = Field(
        title="Deslocamento Mínimo do Centróide no Nível 2 de Fumaça",
        description="Deslocamento vertical normalizado acumulado exigido do centróide de fumaça na janela do Nível 2.",
        ge=0.0,
        le=1.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_2(self) -> float:
        return self.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_2 / (
            self.MAX_PROCESSED_FPS * self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_2
        )

    SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_3: Literal["absolute", "relative"] = Field(
        title="Modo de Cálculo do Nível 3 de Ativação por Centróide de Fumaça",
        description="Modo de cálculo da variação do centróide vertical na janela do Nível 3: 'absolute' para deslocamento percentual absoluto em relação à altura do quadro ou 'relative' para expansão proporcional relativa.",
    )

    SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_3: int = Field(
        title="Tempo de Janela do Nível 3 de Ativação por Centróide de Fumaça (Segundos)",
        description="Duração da janela temporal do degrau 3 para subida lenta ou distante do centróide de fumaça.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_MAX_LENGTH_LEVEL_3(self) -> int:
        return self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_3 * self.MAX_PROCESSED_FPS

    SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_3: float = Field(
        title="Deslocamento Mínimo do Centróide no Nível 3 de Fumaça",
        description="Deslocamento vertical normalizado acumulado exigido do centróide de fumaça na janela do Nível 3.",
        ge=0.0,
        le=1.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_CENTROID_GROWTH_PER_FRAME_LEVEL_3(self) -> float:
        return self.SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_3 / (
            self.MAX_PROCESSED_FPS * self.SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_3
        )

    SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_1: Literal["absolute", "relative"] = Field(
        title="Modo de Cálculo do Nível 1 de Ativação por Cobertura de Fumaça",
        description="Modo de cálculo da variação da área de cobertura na janela do Nível 1: 'absolute' para crescimento em relação à área total do quadro ou 'relative' para crescimento percentual relativo à detecção inicial.",
    )

    SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_1: int = Field(
        title="Tempo de Janela do Nível 1 de Ativação por Cobertura de Fumaça (Segundos)",
        description="Duração da janela temporal do degrau 1 para cálculo da regressão linear de expansão de área de fumaça (resposta rápida).",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_1(self) -> int:
        return self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_1 * self.MAX_PROCESSED_FPS

    SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_1: float = Field(
        title="Crescimento Mínimo de Cobertura no Nível 1 de Fumaça",
        description="Fator ou variação acumulada de expansão de área exigida na janela do Nível 1 (ex: 2.0 para dobrar de tamanho).",
        ge=0.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_1(self) -> float:
        return self.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_1 / (
            self.MAX_PROCESSED_FPS * self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_1
        )

    SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_2: Literal["absolute", "relative"] = Field(
        title="Modo de Cálculo do Nível 2 de Ativação por Cobertura de Fumaça",
        description="Modo de cálculo da variação da área de cobertura na janela do Nível 2: 'absolute' para crescimento em relação à área total do quadro ou 'relative' para crescimento percentual relativo à detecção inicial.",
    )

    SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_2: int = Field(
        title="Tempo de Janela do Nível 2 de Ativação por Cobertura de Fumaça (Segundos)",
        description="Duração da janela temporal do degrau 2 para cálculo de expansão moderada de área de fumaça.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_2(self) -> int:
        return self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_2 * self.MAX_PROCESSED_FPS

    SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_2: float = Field(
        title="Crescimento Mínimo de Cobertura no Nível 2 de Fumaça",
        description="Fator ou variação acumulada de expansão de área exigida na janela do Nível 2.",
        ge=0.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_2(self) -> float:
        return self.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_2 / (
            self.MAX_PROCESSED_FPS * self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_2
        )

    SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_3: Literal["absolute", "relative"] = Field(
        title="Modo de Cálculo do Nível 3 de Ativação por Cobertura de Fumaça",
        description="Modo de cálculo da variação da área de cobertura na janela do Nível 3: 'absolute' para crescimento em relação à área total do quadro ou 'relative' para crescimento percentual relativo à detecção inicial.",
    )

    SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_3: int = Field(
        title="Tempo de Janela do Nível 3 de Ativação por Cobertura de Fumaça (Segundos)",
        description="Duração da janela temporal do degrau 3 para cálculo de expansão lenta e contínua de área de fumaça.",
        gt=0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_MAX_LENGTH_LEVEL_3(self) -> int:
        return self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_3 * self.MAX_PROCESSED_FPS

    SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_3: float = Field(
        title="Crescimento Mínimo de Cobertura no Nível 3 de Fumaça",
        description="Fator ou variação acumulada de expansão de área exigida na janela do Nível 3.",
        ge=0.0,
    )

    @property
    def SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_PER_FRAME_LEVEL_3(self) -> float:
        return self.SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_3 / (
            self.MAX_PROCESSED_FPS * self.SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_3
        )

    RETRY_COUNT: int = Field(
        title="Quantidade Máxima de Tentativas de Reconexão do Fluxo de Vídeo",
        description="Número de tentativas de restabelecimento de conexão em caso de queda do fluxo de vídeo (-1 para tentativas infinitas).",
        ge=-1,
    )
    RETRY_INTERVAL_SECONDS: float = Field(
        title="Intervalo entre Tentativas de Reconexão (Segundos)",
        description="Tempo de espera em segundos entre falhas consecutivas de conexão ao stream de vídeo.",
        ge=0.1,
    )

    @property
    def STORAGE_DIR(self) -> Path:
        return self.ROOT_DIR / "storage"

    @property
    def LOGS_DIR(self) -> Path:
        return self.STORAGE_DIR / "logs"

    LOGS_MAX_AGE_DAYS: int = Field(
        title="Tempo Máximo de Retenção de Arquivos de Log (Dias)",
        description="Prazo de expiração em dias para retenção de logs de eventos e erros no disco.",
        gt=0,
    )

    @property
    def INCIDENTS_DIR(self) -> Path:
        return self.STORAGE_DIR / "incidents"

    INCIDENTS_MAX_AGE_DAYS: int | None = Field(
        default=None,
        title="Tempo Máximo de Retenção de Vídeos de Incidentes (Dias)",
        description="Prazo de expiração em dias para exclusão automática de gravações de incidentes antigos (None para retenção perpétua).",
        gt=0,
    )
    INCIDENTS_MAX_OCCURRENCES: int = Field(
        title="Quantidade Máxima de Arquivos de Incidentes Armazenados",
        description="Limite numérico de arquivos de vídeo de incidentes mantidos no disco; os mais antigos são reciclados ao ultrapassar o limite.",
        gt=0,
    )
    INCIDENTS_FRAME_WIDTH: int = Field(
        title="Largura dos Quadros de Gravação de Incidentes (Pixels)",
        description="Resolução horizontal em pixels para codificação dos arquivos de vídeo gerados pelo gravador de incidentes.",
        gt=0,
    )
    INCIDENTS_FRAME_HEIGHT: int = Field(
        title="Altura dos Quadros de Gravação de Incidentes (Pixels)",
        description="Resolução vertical em pixels para codificação dos arquivos de vídeo gerados pelo gravador de incidentes.",
        gt=0,
    )
    INCIDENTS_PRE_RECORD_TIME_SECONDS: int = Field(
        title="Tempo de Pré-gravação de Incidentes (Segundos)",
        description="Duração do buffer em memória que preserva os segundos imediatamente anteriores ao disparo para compor o início do vídeo de incidente.",
        ge=0,
    )

    @field_validator("INCIDENTS_MAX_AGE_DAYS", mode="before")
    @classmethod
    def _parse_opt(cls, v):
        return int(v) if v else None


config = Config()
for attr in dir(config):
    if not attr.startswith("_"):
        globals()[attr] = getattr(config, attr)
