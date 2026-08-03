from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..core.plugins import Capability, Plugin, PluginDescriptor


class PluginRegistryError(RuntimeError):
    pass


class PluginNotAllowedError(PluginRegistryError):
    pass


class DuplicatePluginError(PluginRegistryError):
    pass


class PluginNotFoundError(PluginRegistryError):
    pass


class AmbiguousPluginError(PluginRegistryError):
    pass


class PluginVersionMismatchError(PluginRegistryError):
    pass


class UnsupportedPluginProfileError(PluginRegistryError):
    pass


@dataclass(frozen=True, slots=True)
class FrozenPluginSelection:
    capability: Capability
    plugin_id: str
    plugin_version: str
    profile: str
    configuration_schema_version: str
    configuration_fingerprint: str


class PluginRegistry:
    """Whitelist, resolve, and freeze plugins at the framework seam."""

    def __init__(self, *, allowed_plugin_ids: Iterable[str]) -> None:
        allowed = frozenset(value.strip() for value in allowed_plugin_ids)
        if "" in allowed:
            raise ValueError("allowed plugin ids must not be empty")
        self._allowed = allowed
        self._plugins: dict[str, Plugin] = {}

    def register(self, plugin: Plugin) -> None:
        descriptor = plugin.descriptor
        plugin_id = descriptor.plugin_id
        if plugin_id not in self._allowed:
            raise PluginNotAllowedError(
                f"plugin is not in the configured allowlist: {plugin_id}"
            )
        if plugin_id in self._plugins:
            raise DuplicatePluginError(f"plugin is already registered: {plugin_id}")
        self._plugins[plugin_id] = plugin

    def resolve(
        self,
        capability: Capability | str,
        *,
        plugin_id: str | None = None,
    ) -> Plugin:
        resolved_capability = Capability(capability)
        if plugin_id is not None:
            plugin = self._plugins.get(plugin_id)
            if plugin is None:
                raise PluginNotFoundError(f"plugin is not registered: {plugin_id}")
            if resolved_capability not in plugin.descriptor.capabilities:
                raise PluginNotFoundError(
                    f"plugin {plugin_id} does not provide {resolved_capability.value}"
                )
            return plugin

        matches = tuple(
            plugin
            for plugin in self._plugins.values()
            if resolved_capability in plugin.descriptor.capabilities
        )
        if not matches:
            raise PluginNotFoundError(
                f"no plugin provides {resolved_capability.value}"
            )
        if len(matches) > 1:
            ids = ", ".join(sorted(item.descriptor.plugin_id for item in matches))
            raise AmbiguousPluginError(
                f"select a plugin for {resolved_capability.value}: {ids}"
            )
        return matches[0]

    def freeze(
        self,
        capability: Capability | str,
        *,
        plugin_id: str | None,
        profile: str,
        configuration: Mapping[str, Any],
        expected_version: str | None = None,
    ) -> FrozenPluginSelection:
        resolved_capability = Capability(capability)
        plugin = self.resolve(resolved_capability, plugin_id=plugin_id)
        descriptor = plugin.descriptor
        if expected_version and descriptor.plugin_version != expected_version:
            raise PluginVersionMismatchError(
                f"plugin {descriptor.plugin_id} version changed: "
                f"expected {expected_version}, got {descriptor.plugin_version}"
            )
        if profile not in descriptor.profiles:
            raise UnsupportedPluginProfileError(
                f"plugin {descriptor.plugin_id} does not support profile: {profile}"
            )
        fingerprint = configuration_fingerprint(configuration)
        return FrozenPluginSelection(
            capability=resolved_capability,
            plugin_id=descriptor.plugin_id,
            plugin_version=descriptor.plugin_version,
            profile=profile,
            configuration_schema_version=(
                descriptor.configuration_schema_version
            ),
            configuration_fingerprint=fingerprint,
        )

    def descriptors(self) -> tuple[PluginDescriptor, ...]:
        return tuple(
            self._plugins[plugin_id].descriptor
            for plugin_id in sorted(self._plugins)
        )


def configuration_fingerprint(configuration: Mapping[str, Any]) -> str:
    try:
        normalized = _normalize(configuration)
        encoded = json.dumps(
            normalized,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise PluginRegistryError(
            "plugin configuration cannot be deterministically fingerprinted"
        ) from exc
    return hashlib.sha256(encoded).hexdigest()


def _normalize(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return {
            "$bytes_sha256": hashlib.sha256(value).hexdigest(),
            "$bytes_size": len(value),
        }
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return _normalize(value.value)
    if is_dataclass(value) and not isinstance(value, type):
        return _normalize(asdict(value))
    if isinstance(value, Mapping):
        return {
            str(key): _normalize(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    if isinstance(value, (set, frozenset)):
        normalized = [_normalize(item) for item in value]
        return sorted(
            normalized,
            key=lambda item: json.dumps(
                item, ensure_ascii=False, sort_keys=True
            ),
        )
    raise TypeError(f"unsupported configuration value type: {type(value).__name__}")
