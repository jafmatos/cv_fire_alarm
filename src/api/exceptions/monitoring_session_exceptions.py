from fastapi import HTTPException, status


class MonitoringSessionNotFoundException(HTTPException):
    def __init__(self):
        super().__init__(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sessão não encontrada"
        )


class MonitoringSessionIsActiveException(HTTPException):
    def __init__(self):
        super().__init__(
            status_code=status.HTTP_409_CONFLICT,
            detail="A sessão está ativa"
        )


class MonitoringSessionIsNotActiveException(HTTPException):
    def __init__(self):
        super().__init__(
            status_code=status.HTTP_409_CONFLICT,
            detail="A sessão não está ativa"
        )


class MonitoringSessionLogFileNotFoundException(HTTPException):
    def __init__(self):
        super().__init__(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Arquivo de logs não encontrado"
        )


class MonitoringSessionIncidentFileNotFoundException(HTTPException):
    def __init__(self):
        super().__init__(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Arquivo de vídeo de incidente não encontrado"
        )


class MonitoringSessionStreamNotFoundException(HTTPException):
    def __init__(self):
        super().__init__(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stream de monitoramento não encontrado"
        )