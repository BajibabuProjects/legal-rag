import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from starlette.exceptions import HTTPException

from app.core.exceptions import ApplicationError

logger = logging.getLogger(__name__)


def error_response(status_code, code, message, headers=None):

    return JSONResponse(
        status_code=status_code,
        content={"success": False, "error": {"code": code, "message": message}},
        headers=headers,
    )


async def application_error_handler(request: Request, exc: ApplicationError):

    logger.error(
        "Application error: %s", exc.code, exc_info=(type(exc), exc, exc.__traceback__)
    )

    return error_response(
        status_code=exc.status_code, code=exc.code, message=exc.message
    )


async def http_exception_handler(request: Request, exc: HTTPException):

    error_codes = {
        400: "BAD_REQUEST",
        401: "UNAUTHORIZED",
        403: "FORBIDDEN",
        404: "NOT_FOUND",
        429: "RATE_LIMIT_EXCEEDED",
        503: "SERVICE_UNAVAILABLE",
    }

    return error_response(
        status_code=exc.status_code,
        code=error_codes.get(exc.status_code, "HTTP_ERROR"),
        message=(exc.detail if isinstance(exc.detail, str) else "Request failed"),
        headers=exc.headers,
    )


async def validation_error_handler(request: Request, exc: RequestValidationError):

    return error_response(
        status_code=422, code="VALIDATION_ERROR", message="Invalid request data"
    )


async def unexpected_error_handler(request: Request, exc: Exception):

    logger.error(
        "Unexpected application error", exc_info=(type(exc), exc, exc.__traceback__)
    )

    return error_response(
        status_code=500,
        code="INTERNAL_SERVER_ERROR",
        message="An unexpected error occurred",
    )


def register_exception_handlers(app: FastAPI):

    app.add_exception_handler(ApplicationError, application_error_handler)

    app.add_exception_handler(HTTPException, http_exception_handler)

    app.add_exception_handler(RequestValidationError, validation_error_handler)

    app.add_exception_handler(Exception, unexpected_error_handler)
