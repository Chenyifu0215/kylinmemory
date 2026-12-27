"""Retry policy shared by L1 extraction and individual L2 scene requests."""
import logging
import random
import re
import time
from collections.abc import Callable
from typing import TypeVar

from kylinmemory.security.redact import redact_sensitive_text

_T = TypeVar("_T")
_CLIENT_ERRORS = {"AuthenticationError", "PermissionDeniedError", "BadRequestError",
                  "NotFoundError", "UnprocessableEntityError"}
# Omit the whole field and its tail, including short credentials that do not
# match a known provider's key format.
_PRIVATE_FIELD = re.compile(
    r"(?i)\b(?:authorization|bearer|api[-_ ]?key|(?:access[-_ ]?)?token|password|secret|"
    r"prompt|messages|request body|response body)\b"
)
logger = logging.getLogger(__name__)


def request_with_retry(layer: str, request: Callable[[], _T], attempts: int, base_delay: float) -> _T:
    attempt = 0
    while True:
        attempt += 1
        try:
            return request()
        except Exception as exc:
            status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
            permanent = status in (400, 401, 403, 404, 422) or type(exc).__name__ in _CLIENT_ERRORS
            # Provider errors may contain credentials and entire request/response bodies.
            if status or permanent:
                summary = f"HTTP {status}" if status else "client error"
            else:
                line = str(exc).strip().partition("\n")[0].partition("\r")[0]
                prefix = _PRIVATE_FIELD.split(line, maxsplit=1)[0]
                summary = redact_sensitive_text(prefix, force=True)[:160]
                if prefix != line:
                    summary += "[redacted]"
            logger.warning("%s request failed (%d/%d) %s: %s", layer, attempt, attempts,
                           type(exc).__name__, summary)
            if permanent or attempt >= attempts:
                raise
            if base_delay:
                time.sleep(min(15.0, base_delay * random.uniform(1.0, 1.25)))
                base_delay = min(15.0, base_delay * 2)
