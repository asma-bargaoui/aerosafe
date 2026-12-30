"""Logging setup with secret redaction to avoid leaking credentials."""

from __future__ import annotations

import logging
import re
import sys

_SECRET_PATTERNS = [
    re.compile(r"(api[_-]?key|token|password|secret)\s*[:=]\s*['\"]?[^\s'\",;]+", re.I),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]+", re.I),
    re.compile(r"://([^:/@\s]+):([^@/\s]+)@"),
]


def redact_secrets(message: str) -> str:
    """Mask obvious credential patterns from log lines."""
    sanitized = message
    for idx, pattern in enumerate(_SECRET_PATTERNS):
        if idx == 2:
            sanitized = pattern.sub(r"://\1:***@", sanitized)
        elif idx == 1:
            sanitized = pattern.sub("Bearer ***", sanitized)
        else:
            sanitized = pattern.sub(r"\1=***", sanitized)
    return sanitized


class SecretMaskingFilter(logging.Filter):
    """Logging filter that scrubs secret-like values from formatted messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            masked = redact_secrets(rendered)
            if masked != rendered:
                record.msg = masked
                record.args = ()
        except Exception:
            pass
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure application-wide logging once with secret masking."""
    root = logging.getLogger()
    log_level = getattr(logging, level.upper(), logging.INFO)
    root.setLevel(log_level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(formatter)
        handler.addFilter(SecretMaskingFilter())
        root.addHandler(handler)
    else:
        for existing_handler in root.handlers:
            existing_handler.setFormatter(formatter)
            if not any(isinstance(f, SecretMaskingFilter) for f in existing_handler.filters):
                existing_handler.addFilter(SecretMaskingFilter())

    # Reduce noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
