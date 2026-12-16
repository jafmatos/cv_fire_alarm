import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from api.config import settings

security = HTTPBasic()

def validate_basic(credentials: Annotated[HTTPBasicCredentials, Depends(security)]):
    correct_username_bytes = bytes(settings.BASIC_AUTH_USERNAME.encode("utf8"))
    correct_password_bytes = bytes(settings.BASIC_AUTH_PASSWORD.encode("utf8"))

    provided_username_bytes = credentials.username.encode("utf8")
    provided_password_bytes = credentials.password.encode("utf8")

    is_username_correct = secrets.compare_digest(provided_username_bytes, correct_username_bytes)
    is_password_correct = secrets.compare_digest(provided_password_bytes, correct_password_bytes)

    if not (is_username_correct and is_password_correct):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Usuário ou senha incorretos",
            headers={"WWW-Authenticate": "Basic"},
        )

    return credentials.username