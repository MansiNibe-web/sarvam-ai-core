import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

_project_id_ctx: ContextVar[str | None] = ContextVar("project_id", default=None)
_job_id_ctx: ContextVar[str | None] = ContextVar("job_id", default=None)
_step_ctx: ContextVar[str | None] = ContextVar("step", default=None)


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON with contextual pipeline fields."""

    _RESERVED_ATTRS = frozenset(
        {
            "args",
            "asctime",
            "created",
            "exc_info",
            "exc_text",
            "filename",
            "funcName",
            "levelname",
            "levelno",
            "lineno",
            "module",
            "msecs",
            "message",
            "msg",
            "name",
            "pathname",
            "process",
            "processName",
            "relativeCreated",
            "stack_info",
            "thread",
            "threadName",
            "taskName",
        }
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "project_id": getattr(record, "project_id", None) or _project_id_ctx.get(),
            "job_id": getattr(record, "job_id", None) or _job_id_ctx.get(),
            "step": getattr(record, "step", None) or _step_ctx.get(),
        }

        for optional_key in ("duration_ms", "model"):
            value = getattr(record, optional_key, None)
            if value is not None:
                payload[optional_key] = value

        for key, value in record.__dict__.items():
            if key in self._RESERVED_ATTRS or key in payload or key.startswith("_"):
                continue
            if "token" in key.lower() or "secret" in key.lower() or "password" in key.lower():
                continue
            payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging to emit structured JSON logs."""
    resolved_level = getattr(logging, level.upper(), logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(StructuredJsonFormatter())

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(resolved_level)


def get_logger(name: str) -> logging.Logger:
    """Return a standard logger configured with structured JSON output."""
    return logging.getLogger(name)


@contextmanager
def log_context(
    project_id: str | None = None,
    job_id: str | None = None,
    step: str | None = None,
) -> Iterator[None]:
    """Bind contextual fields for structured logging within a block."""
    tokens = []
    if project_id is not None:
        tokens.append((_project_id_ctx, _project_id_ctx.set(project_id)))
    if job_id is not None:
        tokens.append((_job_id_ctx, _job_id_ctx.set(job_id)))
    if step is not None:
        tokens.append((_step_ctx, _step_ctx.set(step)))
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)
