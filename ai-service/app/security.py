"""Service-to-service auth: being on the internal network is not enough to reach the AI endpoints."""

import secrets

from fastapi import Header, HTTPException, status

from app.config import get_settings


def verify_service_token(x_service_token: str = Header(default="")) -> None:
    expected = get_settings().AI_SERVICE_TOKEN
    # Fail closed: if the server has no token configured, nobody gets in (not everybody)
    # compare_digest: constant-time comparison, so response timing doesn't leak the token
    if not expected or not secrets.compare_digest(x_service_token.encode(), expected.encode()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid service token")