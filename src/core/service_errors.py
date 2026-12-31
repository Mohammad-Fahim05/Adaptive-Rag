"""Translate dependency failures into actionable HTTP responses."""

from fastapi import HTTPException

from src.core.logger import logger


def service_error(service: str, error: Exception) -> HTTPException:
    response = getattr(error, "response", None)
    upstream_status = getattr(error, "status_code", None)
    if response is not None:
        upstream_status = response.status_code
    logger.warning("%s failed (%s, upstream status %s)", service, type(error).__name__, upstream_status)
    if upstream_status == 429 or (service == "Tavily" and upstream_status in {432, 433}):
        retry_after = response.headers.get("Retry-After") if response is not None else None
        return HTTPException(
            status_code=429,
            detail=f"{service} rate limit or quota reached.",
            headers={"Retry-After": retry_after} if retry_after else None,
        )
    return HTTPException(status_code=503, detail=f"{service} is unavailable.")
