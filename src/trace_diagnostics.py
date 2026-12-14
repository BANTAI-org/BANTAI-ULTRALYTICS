"""Opt-in, secret-safe JSONL tracing for WebRTC diagnostic sessions."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = {"session_id", "timestamp_utc", "monotonic_ns", "component", "event", "data"}


def _safe_ip(value: Any, salt: bytes) -> Any:
    if not isinstance(value, str):
        return value
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return value
    digest = hashlib.sha256(salt + address.packed).hexdigest()[:12]
    return f"ip-{digest}"


def sanitize(value: Any, salt: bytes, key: str = "") -> Any:
    """Remove credential/raw-SDP fields and pseudonymize IP addresses per session."""
    lowered = key.lower()
    if any(part in lowered for part in ("password", "credential", "username", "ice_pwd", "ice_ufrag", "private_key", "sdp")):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(k): sanitize(v, salt, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item, salt, key) for item in value]
    if isinstance(value, str):
        return _safe_ip(value, salt)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


class DiagnosticTrace:
    """Writes one session's sanitized events to a JSON Lines file."""

    def __init__(self, path: str | os.PathLike[str], session_id: str | None = None):
        self.session_id = session_id or str(uuid.uuid4())
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._salt = uuid.UUID(self.session_id).bytes if _is_uuid(self.session_id) else self.session_id.encode()
        self._stream = self.path.open("a", encoding="utf-8")
        self._seen: set[str] = set()
        self._closed = False
        self.emit("session", "trace_started", {"trace_path": self.path.name})

    def emit(self, component: str, event: str, data: dict[str, Any] | None = None) -> None:
        if self._closed:
            return
        record = {
            "session_id": self.session_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "monotonic_ns": time.monotonic_ns(),
            "component": component,
            "event": event,
            "data": sanitize(data or {}, self._salt),
        }
        if not REQUIRED_FIELDS.issubset(record):
            raise ValueError("trace record missing required fields")
        self._stream.write(json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n")
        self._stream.flush()
        self._seen.add(f"{component}.{event}")

    def close(self, outcome: str, error: str | None = None) -> None:
        if self._closed:
            return
        expected = {
            "ice.gathering_started", "ice.gathering_completed", "ice.candidates",
            "ice.connection_state", "dtls.state", "session.remote_description",
            "session.local_description", "session.outcome",
        }
        missing = sorted(expected - self._seen)
        self.emit("session", "missing_events", {"events": missing})
        self.emit("session", "outcome", {"outcome": outcome, "error_type": error})
        self.emit("session", "trace_stopped", {})
        self._closed = True
        self._stream.close()


def _is_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
    except (ValueError, AttributeError):
        return False
    return True
