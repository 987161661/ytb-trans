from __future__ import annotations

from .base import SQLiteStoreBase
from .catalog import CatalogStoreMixin
from .feedback import FeedbackStoreMixin
from .job_control import JobControlStoreMixin
from .job_leases import JobLeaseStoreMixin
from .job_lifecycle import JobLifecycleStoreMixin
from .localization import LocalizationStoreMixin
from .module_testing import ModuleTestingStoreMixin
from .production_faults import ProductionFaultStoreMixin
from .radar import RadarStoreMixin
from .selection import SelectionStoreMixin


class Store(
    CatalogStoreMixin,
    FeedbackStoreMixin,
    SelectionStoreMixin,
    LocalizationStoreMixin,
    ProductionFaultStoreMixin,
    ModuleTestingStoreMixin,
    JobControlStoreMixin,
    JobLeaseStoreMixin,
    JobLifecycleStoreMixin,
    RadarStoreMixin,
    SQLiteStoreBase,
):
    """SQLite adapter for the hub's persistence interfaces.

    The public interface remains compatible with the historical ``Store`` while
    each table family is implemented by a cohesive internal module.
    """
