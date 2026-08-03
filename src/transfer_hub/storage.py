"""Backward-compatible persistence facade.

New code should depend on the repository interfaces in ``transfer_hub.repositories``.
The concrete SQLite adapter is composed in ``transfer_hub.persistence``.
"""

from .persistence import ClosingConnection, SCHEMA, Store

__all__ = ["ClosingConnection", "SCHEMA", "Store"]
