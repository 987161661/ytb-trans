from __future__ import annotations

import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

from ..storage import Store


PRIMARY_GPU_RESOURCE = "gpu.primary"


class ResourceBusyError(RuntimeError):
    """Durable backpressure: another job currently owns the resource."""

    def __init__(
        self,
        resource: str,
        *,
        retry_after_seconds: int = 15,
        capacity: int | None = None,
        requested_units: int = 1,
    ) -> None:
        super().__init__(f"resource is busy: {resource}")
        self.resource = resource
        self.retry_after_seconds = retry_after_seconds
        self.capacity = capacity
        self.requested_units = requested_units


class ResourceLeaseManager:
    """Cross-process bounded leases backed by the existing SQLite store."""

    def __init__(self, store: Store, *, lease_seconds: int = 900) -> None:
        self.store = store
        self.lease_seconds = max(3, lease_seconds)

    def require_available(
        self,
        resource: str,
        owner: str,
        *,
        capacity: int = 1,
        units: int = 1,
        retry_after_seconds: int = 15,
    ) -> None:
        """Atomically probe capacity without holding it during CPU/network work."""
        now = datetime.now(timezone.utc)
        slots = self.store.acquire_resource_slots(
            resource,
            owner,
            capacity=capacity,
            units=units,
            now=now.isoformat(),
            lease_until=(now + timedelta(seconds=self.lease_seconds)).isoformat(),
        )
        if slots is None:
            raise ResourceBusyError(
                resource,
                retry_after_seconds=retry_after_seconds,
                capacity=capacity,
                requested_units=units,
            )
        self.store.release_resource_slots(resource, slots, owner)

    @contextmanager
    def hold(
        self,
        resource: str,
        owner: str,
        *,
        capacity: int = 1,
        units: int = 1,
        retry_after_seconds: int = 15,
    ) -> Iterator[int]:
        now = datetime.now(timezone.utc)
        slots = self.store.acquire_resource_slots(
            resource,
            owner,
            capacity=capacity,
            units=units,
            now=now.isoformat(),
            lease_until=(now + timedelta(seconds=self.lease_seconds)).isoformat(),
        )
        if slots is None:
            raise ResourceBusyError(
                resource,
                retry_after_seconds=retry_after_seconds,
                capacity=capacity,
                requested_units=units,
            )
        heartbeat_stop = threading.Event()
        lease_lost = threading.Event()
        heartbeat = threading.Thread(
            target=self._heartbeat,
            args=(resource, slots, owner, heartbeat_stop, lease_lost),
            name=f"resource-{resource}-{slots[0]}",
            daemon=True,
        )
        heartbeat.start()
        try:
            yield slots[0]
            if lease_lost.is_set():
                raise RuntimeError(
                    f"resource lease ownership was lost: {resource}/{slots}"
                )
        finally:
            heartbeat_stop.set()
            heartbeat.join(timeout=max(1.0, min(self.lease_seconds, 5.0)))
            self.store.release_resource_slots(resource, slots, owner)

    def reservation(
        self,
        resource: str,
        owner: str,
        *,
        capacity: int,
        active_units: int,
        idle_units: int,
        retry_after_seconds: int = 15,
    ) -> ResizableResourceReservation:
        return ResizableResourceReservation(
            self,
            resource,
            owner,
            capacity=capacity,
            active_units=active_units,
            idle_units=idle_units,
            retry_after_seconds=retry_after_seconds,
        )

    def _heartbeat(
        self,
        resource: str,
        slots: tuple[int, ...],
        owner: str,
        stop: threading.Event,
        lease_lost: threading.Event,
    ) -> None:
        interval = max(0.5, min(self.lease_seconds / 3, 30.0))
        while not stop.wait(interval):
            now = datetime.now(timezone.utc)
            try:
                renewed = self.store.renew_resource_slots(
                    resource,
                    slots,
                    owner,
                    now=now.isoformat(),
                    lease_until=(
                        now + timedelta(seconds=self.lease_seconds)
                    ).isoformat(),
                )
            except Exception:
                lease_lost.set()
                return
            if not renewed:
                lease_lost.set()
                return


class ResizableResourceReservation:
    """Lease that expands for an active phase and shrinks while waiting."""

    def __init__(
        self,
        manager: ResourceLeaseManager,
        resource: str,
        owner: str,
        *,
        capacity: int,
        active_units: int,
        idle_units: int,
        retry_after_seconds: int = 15,
    ) -> None:
        if idle_units < 1 or idle_units > active_units:
            raise ValueError("idle units must be between 1 and active units")
        if active_units > capacity:
            raise ValueError("active units cannot exceed resource capacity")
        self._manager = manager
        self._resource = resource
        self._owner = owner
        self._capacity = capacity
        self._active_units = active_units
        self._idle_units = idle_units
        self._retry_after_seconds = retry_after_seconds
        self._slots: tuple[int, ...] = ()
        self._lock = threading.Lock()
        self._heartbeat_stop = threading.Event()
        self._lease_lost = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None
        self._closed = False

    @property
    def units(self) -> int:
        with self._lock:
            return len(self._slots)

    def __enter__(self) -> ResizableResourceReservation:
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.close()

    def acquire_active(self) -> None:
        self._resize(self._active_units)

    def release_to_idle(self) -> None:
        self._resize(self._idle_units)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._heartbeat_stop.set()
        heartbeat = self._heartbeat_thread
        if heartbeat is not None:
            heartbeat.join(
                timeout=max(1.0, min(self._manager.lease_seconds, 5.0))
            )
        with self._lock:
            slots = self._slots
            self._slots = ()
        if slots:
            self._manager.store.release_resource_slots(
                self._resource, slots, self._owner
            )

    def _resize(self, units: int) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("resource reservation is closed")
            if self._lease_lost.is_set():
                raise RuntimeError(
                    "resource lease ownership was lost: "
                    f"{self._resource}/{self._slots}"
                )
            now = datetime.now(timezone.utc)
            slots = self._manager.store.resize_resource_slots(
                self._resource,
                self._owner,
                capacity=self._capacity,
                units=units,
                now=now.isoformat(),
                lease_until=(
                    now + timedelta(seconds=self._manager.lease_seconds)
                ).isoformat(),
            )
            if slots is None:
                raise ResourceBusyError(
                    self._resource,
                    retry_after_seconds=self._retry_after_seconds,
                    capacity=self._capacity,
                    requested_units=units,
                )
            self._slots = slots
            if self._heartbeat_thread is None:
                self._heartbeat_thread = threading.Thread(
                    target=self._heartbeat,
                    name=f"resource-{self._resource}-{self._owner}",
                    daemon=True,
                )
                self._heartbeat_thread.start()

    def _heartbeat(self) -> None:
        interval = max(
            0.5, min(self._manager.lease_seconds / 3, 30.0)
        )
        while not self._heartbeat_stop.wait(interval):
            with self._lock:
                slots = self._slots
                if self._closed:
                    return
                if not slots:
                    continue
                now = datetime.now(timezone.utc)
                try:
                    renewed = self._manager.store.renew_resource_slots(
                        self._resource,
                        slots,
                        self._owner,
                        now=now.isoformat(),
                        lease_until=(
                            now
                            + timedelta(seconds=self._manager.lease_seconds)
                        ).isoformat(),
                    )
                except Exception:
                    self._lease_lost.set()
                    return
                if not renewed:
                    self._lease_lost.set()
                    return


class LeasedCapability:
    """Wrap one plugin method with a named resource lease."""

    def __init__(
        self,
        target: Any,
        manager: ResourceLeaseManager,
        *,
        method: str,
        resource: str,
        owner: str,
        capacity: int = 1,
        units: int = 1,
    ) -> None:
        self._target = target
        self._manager = manager
        self._method = method
        self._resource = resource
        self._owner = owner
        self._capacity = capacity
        self._units = units

    def __getattr__(self, name: str) -> Any:
        value = getattr(self._target, name)
        if name != self._method:
            return value

        def leased_call(*args: Any, **kwargs: Any) -> Any:
            with self._manager.hold(
                self._resource,
                f"{self._owner}:{self._resource}",
                capacity=self._capacity,
                units=self._units,
            ):
                return value(*args, **kwargs)

        return leased_call
