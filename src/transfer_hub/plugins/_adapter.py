from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from transfer_hub.core.plugins import PluginDescriptor, PluginHealth


class PluginPreflightError(RuntimeError):
    """An injected capability dependency is not ready for new work."""


HealthCheck = Callable[[], Mapping[str, Any]]


class DelegatingPlugin:
    """Shared lifecycle implementation for narrow callable adapters."""

    def __init__(
        self,
        descriptor: PluginDescriptor,
        *,
        health_check: HealthCheck | None,
    ) -> None:
        if health_check is not None and not callable(health_check):
            raise TypeError("health_check must be callable")
        self._descriptor = descriptor
        self._health_check = health_check

    @property
    def descriptor(self) -> PluginDescriptor:
        return self._descriptor

    def health(self) -> PluginHealth:
        if self._health_check is None:
            return PluginHealth(
                available=True,
                status="ready",
                details={"mode": "injected_callable"},
            )
        try:
            payload = dict(self._health_check())
        except Exception as exc:
            return PluginHealth(
                available=False,
                status="error",
                details={"error": self._safe_error(exc)},
            )
        available = self._availability(payload)
        status = str(
            payload.get("status")
            or payload.get("state")
            or ("ready" if available else "unavailable")
        )
        details = {
            str(key): (
                "[REDACTED]"
                if self._secret_key(str(key))
                else self._safe_value(value)
            )
            for key, value in payload.items()
            if key
            not in {
                "available",
                "connected",
                "configured",
                "ready",
                "state",
                "status",
            }
        }
        return PluginHealth(
            available=available,
            status=status,
            details=details,
        )

    def preflight(
        self,
        configuration: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        profile = str(configuration.get("profile") or "default")
        if profile not in self.descriptor.profiles:
            raise PluginPreflightError(
                f"{self.descriptor.plugin_id} does not advertise profile: "
                f"{profile}"
            )
        health = self.health()
        if not health.available:
            raise PluginPreflightError(
                f"{self.descriptor.plugin_id} preflight failed: "
                f"{health.status or 'unavailable'}"
            )
        return {
            "ready": True,
            "plugin_id": self.descriptor.plugin_id,
            "plugin_version": self.descriptor.plugin_version,
            "profile": profile,
            "status": health.status,
            "details": health.details,
        }

    @staticmethod
    def require_callable(value: Any, name: str) -> None:
        if not callable(value):
            raise TypeError(f"{name} must be callable")

    @staticmethod
    def _availability(payload: Mapping[str, Any]) -> bool:
        for key in ("available", "ready", "configured", "connected"):
            if key in payload:
                return payload[key] is True
        state = str(payload.get("status") or payload.get("state") or "").casefold()
        if state in {"error", "failed", "incompatible", "missing", "offline"}:
            return False
        return True

    @classmethod
    def _safe_value(cls, value: Any) -> Any:
        if isinstance(value, Mapping):
            output: dict[str, Any] = {}
            for key, item in value.items():
                key_text = str(key)
                if cls._secret_key(key_text):
                    output[key_text] = "[REDACTED]"
                else:
                    output[key_text] = cls._safe_value(item)
            return output
        if isinstance(value, (list, tuple)):
            return [cls._safe_value(item) for item in value]
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return repr(value)

    @staticmethod
    def _safe_error(error: Exception) -> str:
        message = f"{type(error).__name__}: {error}"
        return re.sub(
            (
                r"(?i)\b(api[_-]?key|authorization|cookie|credential|password|"
                r"secret|token)\b\s*[:=]\s*[^\s,;]+"
            ),
            lambda match: f"{match.group(1)}=[REDACTED]",
            message,
        )

    @staticmethod
    def _secret_key(value: str) -> bool:
        normalized = value.lower().replace("-", "_")
        return any(
            marker in normalized
            for marker in (
                "api_key",
                "authorization",
                "cookie",
                "credential",
                "password",
                "secret",
                "token",
            )
        )
