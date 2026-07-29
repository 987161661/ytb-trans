"""Recoverable framework runtime and plugin-host infrastructure."""

from .credential_guard import (
    CredentialGuard,
    CredentialInventory,
    CredentialInventoryEntry,
    CredentialSource,
    SnapshotReceipt,
    SnapshotRestoreReceipt,
    SnapshotVerification,
    WindowsDPAPIProtector,
)
from .registry import (
    FrozenPluginSelection,
    PluginRegistry,
    configuration_fingerprint,
)

__all__ = [
    "CredentialGuard",
    "CredentialInventory",
    "CredentialInventoryEntry",
    "CredentialSource",
    "FrozenPluginSelection",
    "PluginRegistry",
    "configuration_fingerprint",
    "SnapshotReceipt",
    "SnapshotRestoreReceipt",
    "SnapshotVerification",
    "WindowsDPAPIProtector",
]
