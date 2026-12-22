"""One error envelope; no tracebacks leave the server."""
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from leafwitness.core.validation import InvalidInput
from leafwitness.observability.logging import event


def envelope(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def install(app: FastAPI) -> None:
    @app.exception_handler(InvalidInput)
    async def invalid(_: Request, exc: InvalidInput):
        return envelope(422, "invalid_input", str(exc))

    @app.exception_handler(RequestValidationError)
    async def schema(_: Request, exc: RequestValidationError):
        first = exc.errors()[0]
        return envelope(422, "invalid_request", f"{'.'.join(map(str, first['loc'][1:]))}: {first['msg']}")

    @app.exception_handler(HTTPException)
    async def http(_: Request, exc: HTTPException):
        return envelope(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(Exception)
    async def crash(_: Request, exc: Exception):
        event("unhandled_error", type=type(exc).__name__)
        return envelope(500, "internal_error", "Something failed on the server.")
