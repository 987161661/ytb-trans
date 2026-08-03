from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..feedback import METRIC_JOB_KIND, METRIC_WINDOWS
from ..models import Candidate, CandidateState, Creator, Prediction, utc_now


class JobLeaseStoreMixin:
    def claim_job(
        self, worker_id: str, now: str, lease_until: str
    ) -> dict[str, Any] | None:
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            stale = connection.execute(
                """SELECT id,kind,attempts,max_attempts FROM jobs
                WHERE status='running' AND lease_until<>'' AND lease_until<?""",
                (now,),
            ).fetchall()
            for row in stale:
                coordinator = row["kind"] == "production.campaign"
                exhausted = (
                    not coordinator
                    and row["attempts"] >= row["max_attempts"]
                )
                connection.execute(
                    """UPDATE jobs SET status=?,lease_owner='',lease_until='',
                    attempts=?,available_at=?,updated_at=?,
                    last_error='worker lease expired'
                    WHERE id=?""",
                    (
                        "dead" if exhausted else "queued",
                        0 if coordinator else row["attempts"],
                        now,
                        now,
                        row["id"],
                    ),
                )
                self._add_job_event(
                    connection,
                    row["id"],
                    "lease_expired_dead" if exhausted else "lease_expired",
                    {
                        "requeued_at": None if exhausted else now,
                        "attempt": row["attempts"],
                        "max_attempts": row["max_attempts"],
                    },
                )
                if exhausted:
                    failed_row = connection.execute(
                        "SELECT * FROM jobs WHERE id=?", (row["id"],)
                    ).fetchone()
                    self._archive_production_fault(
                        connection,
                        failed_row,
                        error="worker lease expired",
                        now=now,
                    )
            blocked = connection.execute(
                """SELECT DISTINCT child.id,dependency.id AS dependency_id,
                dependency.status AS dependency_status
                FROM jobs AS child
                JOIN job_dependencies AS link ON link.job_id=child.id
                JOIN jobs AS dependency ON dependency.id=link.dependency_job_id
                WHERE child.status='queued'
                AND dependency.status IN ('dead','cancelled','blocked')"""
            ).fetchall()
            for blocked_row in blocked:
                cursor = connection.execute(
                    """UPDATE jobs SET status='blocked',lease_owner='',
                    lease_until='',last_error=?,updated_at=?
                    WHERE id=? AND status='queued'""",
                    (
                        "dependency did not succeed: "
                        f"{blocked_row['dependency_id']} "
                        f"({blocked_row['dependency_status']})",
                        now,
                        blocked_row["id"],
                    ),
                )
                if cursor.rowcount == 1:
                    self._add_job_event(
                        connection,
                        blocked_row["id"],
                        "dependency_blocked",
                        {
                            "dependency_job_id": blocked_row[
                                "dependency_id"
                            ],
                            "dependency_status": blocked_row[
                                "dependency_status"
                            ],
                        },
                    )
            row = connection.execute(
                """SELECT * FROM jobs WHERE status='queued' AND available_at<=?
                AND NOT (
                  EXISTS (
                    SELECT 1 FROM runtime_controls
                    WHERE key='production_paused' AND value='1'
                  )
                  AND (kind='production.campaign'
                       OR kind LIKE 'production.campaign.%'
                       OR kind='candidate.production'
                       OR kind LIKE 'candidate.production.%')
                )
                AND NOT EXISTS (
                  SELECT 1 FROM job_dependencies AS link
                  JOIN jobs AS dependency ON dependency.id=link.dependency_job_id
                  WHERE link.job_id=jobs.id AND dependency.status<>'succeeded'
                )
                ORDER BY priority DESC,created_at ASC LIMIT 1""",
                (now,),
            ).fetchone()
            if not row:
                return None
            connection.execute(
                """UPDATE jobs SET status='running',attempts=attempts+1,
                lease_owner=?,lease_until=?,updated_at=? WHERE id=?""",
                (worker_id, lease_until, now, row["id"]),
            )
            self._add_job_event(
                connection,
                row["id"],
                "started",
                {
                    "worker_id": worker_id,
                    "attempt": row["attempts"] + 1,
                    "lease_until": lease_until,
                },
            )
            claimed = connection.execute(
                "SELECT * FROM jobs WHERE id=?", (row["id"],)
            ).fetchone()
        return self._job_row(claimed)

    def renew_job_lease(
            self, job_id: str, worker_id: str, now: str, lease_until: str
        ) -> bool:
            """Extend a running job lease only while the caller still owns it."""
            with self.connect() as connection:
                cursor = connection.execute(
                    """UPDATE jobs SET lease_until=?,updated_at=?
                    WHERE id=? AND status='running' AND lease_owner=?""",
                    (lease_until, now, job_id, worker_id),
                )
                renewed = cursor.rowcount == 1
                if renewed:
                    self._add_job_event(
                        connection,
                        job_id,
                        "heartbeat",
                        {"worker_id": worker_id, "lease_until": lease_until},
                    )
            return renewed

    def acquire_resource_lease(
            self,
            resource: str,
            owner: str,
            *,
            capacity: int,
            now: str,
            lease_until: str,
        ) -> int | None:
            """Atomically reserve one bounded cross-process resource slot."""
            slots = self.acquire_resource_slots(
                resource,
                owner,
                capacity=capacity,
                units=1,
                now=now,
                lease_until=lease_until,
            )
            return None if slots is None else slots[0]

    def acquire_resource_slots(
            self,
            resource: str,
            owner: str,
            *,
            capacity: int,
            units: int,
            now: str,
            lease_until: str,
        ) -> tuple[int, ...] | None:
            """Atomically reserve weighted slots from a cross-process budget."""
            normalized_resource = resource.strip()
            normalized_owner = owner.strip()
            if not normalized_resource or not normalized_owner:
                raise ValueError("resource and owner are required")
            if capacity < 1 or capacity > 64:
                raise ValueError("resource capacity must be between 1 and 64")
            if units < 1 or units > capacity:
                raise ValueError("resource units must be between 1 and capacity")
            with self.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    "DELETE FROM resource_leases WHERE lease_until<?", (now,)
                )
                existing = tuple(
                    int(row["slot"])
                    for row in connection.execute(
                    """SELECT slot FROM resource_leases
                    WHERE resource=? AND owner=? ORDER BY slot""",
                    (normalized_resource, normalized_owner),
                    )
                )
                if existing:
                    if len(existing) != units:
                        raise ValueError(
                            "an active resource owner cannot change requested units"
                        )
                    connection.execute(
                        """UPDATE resource_leases SET lease_until=?,updated_at=?
                        WHERE resource=? AND owner=?""",
                        (
                            lease_until,
                            now,
                            normalized_resource,
                            normalized_owner,
                        ),
                    )
                    return existing
                occupied = {
                    int(row["slot"])
                    for row in connection.execute(
                        "SELECT slot FROM resource_leases WHERE resource=?",
                        (normalized_resource,),
                    )
                }
                available = tuple(
                    candidate
                    for candidate in range(capacity)
                    if candidate not in occupied
                )
                if len(available) < units:
                    return None
                slots = available[:units]
                connection.executemany(
                    """INSERT INTO resource_leases(
                    resource,slot,owner,lease_until,updated_at
                    ) VALUES(?,?,?,?,?)""",
                    [
                        (
                            normalized_resource,
                            slot,
                            normalized_owner,
                            lease_until,
                            now,
                        )
                        for slot in slots
                    ],
                )
                return slots

    def resize_resource_slots(
            self,
            resource: str,
            owner: str,
            *,
            capacity: int,
            units: int,
            now: str,
            lease_until: str,
        ) -> tuple[int, ...] | None:
            """Atomically resize one owner's weighted lease without overbooking.

            A failed expansion leaves the owner's existing slots intact. Shrinks
            release the highest-numbered slots first so other work can immediately
            consume the returned capacity.
            """
            normalized_resource = resource.strip()
            normalized_owner = owner.strip()
            if not normalized_resource or not normalized_owner:
                raise ValueError("resource and owner are required")
            if capacity < 1 or capacity > 64:
                raise ValueError("resource capacity must be between 1 and 64")
            if units < 0 or units > capacity:
                raise ValueError("resource units must be between 0 and capacity")
            with self.connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    "DELETE FROM resource_leases WHERE lease_until<?", (now,)
                )
                existing = tuple(
                    int(row["slot"])
                    for row in connection.execute(
                        """SELECT slot FROM resource_leases
                        WHERE resource=? AND owner=? ORDER BY slot""",
                        (normalized_resource, normalized_owner),
                    )
                )
                if units == len(existing):
                    if existing:
                        connection.execute(
                            """UPDATE resource_leases
                            SET lease_until=?,updated_at=?
                            WHERE resource=? AND owner=?""",
                            (
                                lease_until,
                                now,
                                normalized_resource,
                                normalized_owner,
                            ),
                        )
                    return existing
                if units < len(existing):
                    released = existing[units:]
                    placeholders = ",".join("?" for _slot in released)
                    connection.execute(
                        f"""DELETE FROM resource_leases
                        WHERE resource=? AND owner=?
                        AND slot IN ({placeholders})""",
                        (normalized_resource, normalized_owner, *released),
                    )
                    kept = existing[:units]
                    if kept:
                        connection.execute(
                            """UPDATE resource_leases
                            SET lease_until=?,updated_at=?
                            WHERE resource=? AND owner=?""",
                            (
                                lease_until,
                                now,
                                normalized_resource,
                                normalized_owner,
                            ),
                        )
                    return kept

                occupied = {
                    int(row["slot"])
                    for row in connection.execute(
                        "SELECT slot FROM resource_leases WHERE resource=?",
                        (normalized_resource,),
                    )
                }
                available = tuple(
                    candidate
                    for candidate in range(capacity)
                    if candidate not in occupied
                )
                additional = units - len(existing)
                if len(available) < additional:
                    if existing:
                        connection.execute(
                            """UPDATE resource_leases
                            SET lease_until=?,updated_at=?
                            WHERE resource=? AND owner=?""",
                            (
                                lease_until,
                                now,
                                normalized_resource,
                                normalized_owner,
                            ),
                        )
                    return None
                added = available[:additional]
                connection.executemany(
                    """INSERT INTO resource_leases(
                    resource,slot,owner,lease_until,updated_at
                    ) VALUES(?,?,?,?,?)""",
                    [
                        (
                            normalized_resource,
                            slot,
                            normalized_owner,
                            lease_until,
                            now,
                        )
                        for slot in added
                    ],
                )
                if existing:
                    connection.execute(
                        """UPDATE resource_leases
                        SET lease_until=?,updated_at=?
                        WHERE resource=? AND owner=?""",
                        (
                            lease_until,
                            now,
                            normalized_resource,
                            normalized_owner,
                        ),
                    )
                return tuple(sorted((*existing, *added)))

    def renew_resource_lease(
            self,
            resource: str,
            slot: int,
            owner: str,
            *,
            now: str,
            lease_until: str,
        ) -> bool:
            with self.connect() as connection:
                cursor = connection.execute(
                    """UPDATE resource_leases SET lease_until=?,updated_at=?
                    WHERE resource=? AND slot=? AND owner=?""",
                    (lease_until, now, resource, slot, owner),
                )
            return cursor.rowcount == 1

    def renew_resource_slots(
            self,
            resource: str,
            slots: tuple[int, ...],
            owner: str,
            *,
            now: str,
            lease_until: str,
        ) -> bool:
            normalized_slots = tuple(dict.fromkeys(int(slot) for slot in slots))
            if not normalized_slots:
                return False
            placeholders = ",".join("?" for _slot in normalized_slots)
            with self.connect() as connection:
                cursor = connection.execute(
                    f"""UPDATE resource_leases SET lease_until=?,updated_at=?
                    WHERE resource=? AND owner=? AND slot IN ({placeholders})""",
                    (
                        lease_until,
                        now,
                        resource,
                        owner,
                        *normalized_slots,
                    ),
                )
            return cursor.rowcount == len(normalized_slots)

    def release_resource_lease(
            self, resource: str, slot: int, owner: str
        ) -> bool:
            with self.connect() as connection:
                cursor = connection.execute(
                    """DELETE FROM resource_leases
                    WHERE resource=? AND slot=? AND owner=?""",
                    (resource, slot, owner),
                )
            return cursor.rowcount == 1

    def release_resource_slots(
            self, resource: str, slots: tuple[int, ...], owner: str
        ) -> bool:
            normalized_slots = tuple(dict.fromkeys(int(slot) for slot in slots))
            if not normalized_slots:
                return False
            placeholders = ",".join("?" for _slot in normalized_slots)
            with self.connect() as connection:
                cursor = connection.execute(
                    f"""DELETE FROM resource_leases
                    WHERE resource=? AND owner=? AND slot IN ({placeholders})""",
                    (resource, owner, *normalized_slots),
                )
            return cursor.rowcount == len(normalized_slots)

    def list_resource_leases(self) -> list[dict[str, Any]]:
            with self.connect() as connection:
                rows = connection.execute(
                    """SELECT resource,MIN(slot) AS slot,owner,COUNT(*) AS units,
                    MAX(lease_until) AS lease_until,MAX(updated_at) AS updated_at
                    FROM resource_leases GROUP BY resource,owner
                    ORDER BY resource,slot"""
                ).fetchall()
            return [dict(row) for row in rows]
