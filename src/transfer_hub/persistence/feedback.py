from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..feedback import METRIC_JOB_KIND, METRIC_WINDOWS
from ..models import Candidate, CandidateState, Creator, Prediction, utc_now


class FeedbackStoreMixin:
    def record_metric_snapshot(
        self,
        *,
        candidate_id: str,
        bvid: str,
        window: str,
        visibility: str,
        metrics: dict[str, Any] | None,
        source: str,
        error: str = "",
        raw_payload: dict[str, Any] | None = None,
        observed_at: str | None = None,
    ) -> dict[str, Any]:
        counters = metrics or {}
        captured_at = observed_at or utc_now()
        values = {
            key: (int(counters[key]) if counters.get(key) is not None else None)
            for key in (
                "views",
                "likes",
                "comments",
                "coins",
                "favorites",
                "danmaku",
                "shares",
            )
        }
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO metric_snapshots(
                  candidate_id,bvid,window,observed_at,visibility,
                  views,likes,comments,coins,favorites,danmaku,shares,
                  source,error,raw_payload
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(candidate_id,bvid,window) DO UPDATE SET
                  observed_at=excluded.observed_at,
                  visibility=excluded.visibility,
                  views=excluded.views,
                  likes=excluded.likes,
                  comments=excluded.comments,
                  coins=excluded.coins,
                  favorites=excluded.favorites,
                  danmaku=excluded.danmaku,
                  shares=excluded.shares,
                  source=excluded.source,
                  error=excluded.error,
                  raw_payload=excluded.raw_payload""",
                (
                    candidate_id,
                    bvid,
                    window,
                    captured_at,
                    visibility,
                    values["views"],
                    values["likes"],
                    values["comments"],
                    values["coins"],
                    values["favorites"],
                    values["danmaku"],
                    values["shares"],
                    source,
                    error[-3000:],
                    json.dumps(raw_payload or {}, ensure_ascii=False),
                ),
            )
        return {
            "candidate_id": candidate_id,
            "bvid": bvid,
            "window": window,
            "observed_at": captured_at,
            "visibility": visibility,
            **values,
            "source": source,
            "error": error[-3000:],
        }

    def record_creator_metric_snapshot(
            self,
            *,
            candidate_id: str,
            bvid: str,
            window: str,
            analytics: dict[str, Any],
            public_metrics: dict[str, Any],
        ) -> dict[str, Any]:
            """Persist strategy-relevant creator analytics as typed relational data."""

            maturity = analytics.get("maturity") or {}
            account = analytics.get("account") or {}
            cover = analytics.get("cover_click") or {}
            bounce = analytics.get("bounce_3s") or {}
            interaction = analytics.get("interaction") or {}
            audience = analytics.get("audience") or {}
            conversion = analytics.get("follower_conversion") or {}
            playback = analytics.get("playback") or {}
            positive_score = sum(
                max(float(public_metrics.get(key) or 0), 0.0) * weight
                for key, weight in (
                    ("likes", 0.2),
                    ("coins", 0.2),
                    ("favorites", 0.2),
                    ("shares", 0.3),
                    ("danmaku", 0.1),
                    ("comments", 0.2),
                )
            )
            completion = playback.get("average_progress_ratio")
            exposure_base = (
                round(positive_score * float(completion), 8)
                if completion is not None
                else None
            )
            observed_at = str(analytics.get("observed_at") or utc_now())
            values = {
                "candidate_id": candidate_id,
                "bvid": bvid,
                "window": window,
                "observed_at": observed_at,
                "analytics_status": str(analytics.get("status") or "unknown"),
                "hourly_ready": int(bool(maturity.get("hourly_metrics_ready"))),
                "daily_ready": int(bool(maturity.get("daily_metrics_ready"))),
                "account_followers": account.get("followers"),
                "cover_click_rate": cover.get("rate"),
                "cover_click_fan_rate": cover.get("fan_rate"),
                "cover_click_visitor_rate": cover.get("visitor_rate"),
                "bounce_3s_rate": bounce.get("rate"),
                "bounce_3s_fan_rate": bounce.get("fan_rate"),
                "bounce_3s_visitor_rate": bounce.get("visitor_rate"),
                "interaction_rate": interaction.get("rate"),
                "interaction_fan_rate": interaction.get("fan_rate"),
                "interaction_visitor_rate": interaction.get("visitor_rate"),
                "audience_fan_rate": audience.get("fan_play_rate"),
                "audience_visitor_rate": audience.get("visitor_play_rate"),
                "play_to_follower_rate": conversion.get("play_to_follower_rate"),
                "followers_gained": conversion.get("followers_gained"),
                "followers_lost": conversion.get("followers_lost"),
                "average_progress_seconds": playback.get(
                    "average_progress_seconds"
                ),
                "average_progress_ratio": completion,
                "video_duration_seconds": playback.get("duration_seconds"),
                "positive_interaction_score": round(positive_score, 8),
                "exposure_base_index": exposure_base,
                "negative_index_complete": int(
                    bounce.get("rate") is not None
                    and "dislikes"
                    not in (analytics.get("unavailable_metrics") or [])
                ),
                "raw_payload": json.dumps(
                    analytics, ensure_ascii=False, sort_keys=True
                ),
            }
            columns = tuple(values)
            placeholders = ",".join(f":{name}" for name in columns)
            updates = ",".join(
                f"{name}=excluded.{name}"
                for name in columns
                if name not in {"candidate_id", "bvid", "window"}
            )
            with self.connect() as connection:
                row = connection.execute(
                    """SELECT id FROM metric_snapshots
                    WHERE candidate_id=? AND bvid=? AND window=?""",
                    (candidate_id, bvid, window),
                ).fetchone()
                if not row:
                    raise KeyError("public metric snapshot must be stored first")
                values["metric_snapshot_id"] = int(row["id"])
                all_columns = ("metric_snapshot_id", *columns)
                connection.execute(
                    f"""INSERT INTO creator_metric_snapshots(
                    {','.join(all_columns)}) VALUES(
                    :metric_snapshot_id,{placeholders})
                    ON CONFLICT(candidate_id,bvid,window) DO UPDATE SET
                    metric_snapshot_id=excluded.metric_snapshot_id,{updates}""",
                    values,
                )
                for item in analytics.get("hourly_play_growth") or []:
                    timestamp = item.get("timestamp")
                    increment = item.get("increment")
                    if timestamp is None or increment is None:
                        continue
                    connection.execute(
                        """INSERT INTO hourly_play_growth(
                        candidate_id,bvid,hour_timestamp,play_increment,
                        secondary_increment,source_window,observed_at
                        ) VALUES(?,?,?,?,?,?,?)
                        ON CONFLICT(candidate_id,bvid,hour_timestamp) DO UPDATE SET
                        play_increment=excluded.play_increment,
                        secondary_increment=excluded.secondary_increment,
                        source_window=excluded.source_window,
                        observed_at=excluded.observed_at""",
                        (
                            candidate_id,
                            bvid,
                            int(timestamp),
                            int(increment),
                            item.get("secondary_increment"),
                            window,
                            observed_at,
                        ),
                    )
                retention = (analytics.get("playback") or {}).get(
                    "retention_curve"
                ) or []
                connection.execute(
                    """DELETE FROM audience_retention_points
                    WHERE candidate_id=? AND bvid=? AND observed_at=?""",
                    (candidate_id, bvid, observed_at),
                )
                for index, item in enumerate(retention):
                    connection.execute(
                        """INSERT INTO audience_retention_points(
                        candidate_id,bvid,observed_at,point_index,time_key,
                        audience_value,audience_total,segment_type
                        ) VALUES(?,?,?,?,?,?,?,?)""",
                        (
                            candidate_id,
                            bvid,
                            observed_at,
                            index,
                            item.get("time_key"),
                            item.get("value"),
                            item.get("total"),
                            str(item.get("type") or ""),
                        ),
                    )
                saved = connection.execute(
                    """SELECT * FROM creator_metric_snapshots
                    WHERE candidate_id=? AND bvid=? AND window=?""",
                    (candidate_id, bvid, window),
                ).fetchone()
            assert saved is not None
            result = dict(saved)
            result["raw_payload"] = json.loads(result["raw_payload"] or "{}")
            return result

    def list_creator_metric_snapshots(
            self, candidate_id: str | None = None
        ) -> list[dict[str, Any]]:
            query = "SELECT * FROM creator_metric_snapshots"
            params: tuple[Any, ...] = ()
            if candidate_id:
                query += " WHERE candidate_id=?"
                params = (candidate_id,)
            query += " ORDER BY observed_at,metric_snapshot_id"
            with self.connect() as connection:
                rows = connection.execute(query, params).fetchall()
            return [
                {
                    **dict(row),
                    "raw_payload": json.loads(row["raw_payload"] or "{}"),
                }
                for row in rows
            ]
    def list_hourly_play_growth(
            self, candidate_id: str | None = None
        ) -> list[dict[str, Any]]:
            query = "SELECT * FROM hourly_play_growth"
            params: tuple[Any, ...] = ()
            if candidate_id:
                query += " WHERE candidate_id=?"
                params = (candidate_id,)
            query += " ORDER BY hour_timestamp"
            with self.connect() as connection:
                rows = connection.execute(query, params).fetchall()
            return [dict(row) for row in rows]

    def list_metric_snapshots(
            self, candidate_id: str | None = None, bvid: str | None = None
        ) -> list[dict[str, Any]]:
            where: list[str] = []
            params: list[str] = []
            if candidate_id:
                where.append("candidate_id=?")
                params.append(candidate_id)
            if bvid:
                where.append("bvid=?")
                params.append(bvid)
            query = "SELECT * FROM metric_snapshots"
            if where:
                query += " WHERE " + " AND ".join(where)
            query += " ORDER BY observed_at, id"
            with self.connect() as connection:
                rows = connection.execute(query, tuple(params)).fetchall()
            return [
                {
                    **dict(row),
                    "raw_payload": json.loads(row["raw_payload"] or "{}"),
                }
                for row in rows
            ]

    @staticmethod
    def _feedback_analysis_row(row: sqlite3.Row) -> dict[str, Any]:
            return {
                "id": row["id"],
                "protocol": row["protocol"],
                "input_hash": row["input_hash"],
                "status": row["status"],
                "model": row["model"],
                "input_payload": json.loads(row["input_payload"] or "{}"),
                "result": json.loads(row["result"] or "{}"),
                "error": row["error"],
                "created_at": row["created_at"],
                "finished_at": row["finished_at"],
            }

    def create_feedback_analysis(
            self,
            *,
            run_id: str,
            protocol: str,
            input_hash: str,
            model: str,
            input_payload: dict[str, Any],
        ) -> dict[str, Any]:
            with self.connect() as connection:
                connection.execute(
                    """INSERT INTO feedback_analysis_runs(
                      id,protocol,input_hash,status,model,input_payload,result,error,
                      created_at,finished_at
                    ) VALUES(?,?,?,'running',?,?,'{}','',?,'')""",
                    (
                        run_id,
                        protocol,
                        input_hash,
                        model,
                        json.dumps(input_payload, ensure_ascii=False, sort_keys=True),
                        utc_now(),
                    ),
                )
                row = connection.execute(
                    "SELECT * FROM feedback_analysis_runs WHERE id=?", (run_id,)
                ).fetchone()
            assert row is not None
            return self._feedback_analysis_row(row)

    def complete_feedback_analysis(
            self, run_id: str, *, result: dict[str, Any], model: str
        ) -> dict[str, Any]:
            with self.connect() as connection:
                cursor = connection.execute(
                    """UPDATE feedback_analysis_runs SET
                      status='succeeded',model=?,result=?,error='',finished_at=?
                    WHERE id=?""",
                    (
                        model,
                        json.dumps(result, ensure_ascii=False, sort_keys=True),
                        utc_now(),
                        run_id,
                    ),
                )
                if cursor.rowcount != 1:
                    raise KeyError(f"feedback analysis run not found: {run_id}")
                row = connection.execute(
                    "SELECT * FROM feedback_analysis_runs WHERE id=?", (run_id,)
                ).fetchone()
            assert row is not None
            return self._feedback_analysis_row(row)

    def fail_feedback_analysis(self, run_id: str, *, error: str) -> dict[str, Any]:
            with self.connect() as connection:
                cursor = connection.execute(
                    """UPDATE feedback_analysis_runs SET
                      status='failed',error=?,finished_at=? WHERE id=?""",
                    (str(error)[-4000:], utc_now(), run_id),
                )
                if cursor.rowcount != 1:
                    raise KeyError(f"feedback analysis run not found: {run_id}")
                row = connection.execute(
                    "SELECT * FROM feedback_analysis_runs WHERE id=?", (run_id,)
                ).fetchone()
            assert row is not None
            return self._feedback_analysis_row(row)

    def latest_feedback_analysis(self) -> dict[str, Any] | None:
            with self.connect() as connection:
                row = connection.execute(
                    """SELECT * FROM feedback_analysis_runs
                    ORDER BY created_at DESC LIMIT 1"""
                ).fetchone()
            return self._feedback_analysis_row(row) if row else None

    def list_feedback_analyses(self, limit: int = 20) -> list[dict[str, Any]]:
            with self.connect() as connection:
                rows = connection.execute(
                    """SELECT * FROM feedback_analysis_runs
                    ORDER BY created_at DESC LIMIT ?""",
                    (max(1, min(int(limit), 100)),),
                ).fetchall()
            return [self._feedback_analysis_row(row) for row in rows]

    @staticmethod
    def _strategy_proposal_row(row: sqlite3.Row) -> dict[str, Any]:
            item = dict(row)
            item["base_profile"] = json.loads(item["base_profile"] or "{}")
            item["proposal"] = json.loads(item["proposal"] or "{}")
            return item

    def create_strategy_proposal(
            self,
            *,
            proposal_id: str,
            analysis_run_id: str,
            protocol: str,
            base_profile: dict[str, Any],
            proposal: dict[str, Any],
        ) -> dict[str, Any]:
            with self.connect() as connection:
                connection.execute(
                    """INSERT INTO strategy_proposals(
                    id,analysis_run_id,protocol,status,base_profile,proposal,
                    review_note,created_at,reviewed_at,applied_at
                    ) VALUES(?,?,?,'awaiting_review',?,?,'',?,'','')""",
                    (
                        proposal_id,
                        analysis_run_id,
                        protocol,
                        json.dumps(base_profile, ensure_ascii=False, sort_keys=True),
                        json.dumps(proposal, ensure_ascii=False, sort_keys=True),
                        utc_now(),
                    ),
                )
                row = connection.execute(
                    "SELECT * FROM strategy_proposals WHERE id=?",
                    (proposal_id,),
                ).fetchone()
            assert row is not None
            return self._strategy_proposal_row(row)

    def get_strategy_proposal(self, proposal_id: str) -> dict[str, Any]:
            with self.connect() as connection:
                row = connection.execute(
                    "SELECT * FROM strategy_proposals WHERE id=?",
                    (proposal_id,),
                ).fetchone()
            if not row:
                raise KeyError(f"strategy proposal not found: {proposal_id}")
            return self._strategy_proposal_row(row)

    def list_strategy_proposals(self, limit: int = 50) -> list[dict[str, Any]]:
            with self.connect() as connection:
                rows = connection.execute(
                    """SELECT * FROM strategy_proposals
                    ORDER BY created_at DESC LIMIT ?""",
                    (max(1, min(int(limit), 200)),),
                ).fetchall()
            return [self._strategy_proposal_row(row) for row in rows]

    def reject_strategy_proposal(
            self, proposal_id: str, *, note: str = ""
        ) -> dict[str, Any]:
            with self.connect() as connection:
                cursor = connection.execute(
                    """UPDATE strategy_proposals SET status='rejected',
                    review_note=?,reviewed_at=?
                    WHERE id=? AND status='awaiting_review'""",
                    (str(note)[:2000], utc_now(), proposal_id),
                )
                if cursor.rowcount != 1:
                    raise ValueError(
                        "strategy proposal is not awaiting operator review"
                    )
                row = connection.execute(
                    "SELECT * FROM strategy_proposals WHERE id=?",
                    (proposal_id,),
                ).fetchone()
            assert row is not None
            return self._strategy_proposal_row(row)

    def activate_strategy_profile(
            self,
            *,
            proposal_id: str,
            version: str,
            parent_version: str,
            profile: dict[str, Any],
            note: str = "",
        ) -> dict[str, Any]:
            now = utc_now()
            with self.connect() as connection:
                proposal = connection.execute(
                    "SELECT * FROM strategy_proposals WHERE id=?",
                    (proposal_id,),
                ).fetchone()
                if not proposal:
                    raise KeyError(f"strategy proposal not found: {proposal_id}")
                if proposal["status"] != "awaiting_review":
                    raise ValueError(
                        "strategy proposal is not awaiting operator review"
                    )
                connection.execute(
                    """UPDATE strategy_profiles SET status='superseded'
                    WHERE status='active'"""
                )
                connection.execute(
                    """INSERT INTO strategy_profiles(
                    version,parent_version,source_proposal_id,status,profile,
                    created_at,activated_at
                    ) VALUES(?,?,?,'active',?,?,?)""",
                    (
                        version,
                        parent_version,
                        proposal_id,
                        json.dumps(profile, ensure_ascii=False, sort_keys=True),
                        now,
                        now,
                    ),
                )
                connection.execute(
                    """UPDATE strategy_proposals SET status='applied',
                    review_note=?,reviewed_at=?,applied_at=? WHERE id=?""",
                    (str(note)[:2000], now, now, proposal_id),
                )
                row = connection.execute(
                    "SELECT * FROM strategy_profiles WHERE version=?",
                    (version,),
                ).fetchone()
            assert row is not None
            item = dict(row)
            item["profile"] = json.loads(item["profile"] or "{}")
            return item

    def active_strategy_profile(self) -> dict[str, Any] | None:
            with self.connect() as connection:
                row = connection.execute(
                    """SELECT * FROM strategy_profiles
                    WHERE status='active' ORDER BY activated_at DESC LIMIT 1"""
                ).fetchone()
            if not row:
                return None
            item = dict(row)
            item["profile"] = json.loads(item["profile"] or "{}")
            return item

    def playback_dashboard(self) -> dict[str, Any]:
            """Build the read model used by the playback-feedback console page."""

            published = self.list_candidates(CandidateState.PUBLISHED.value)
            window_order = {key: index for index, (key, _) in enumerate(METRIC_WINDOWS)}
            with self.connect() as connection:
                snapshots = [
                    {
                        **dict(row),
                        "raw_payload": json.loads(row["raw_payload"] or "{}"),
                    }
                    for row in connection.execute(
                        "SELECT * FROM metric_snapshots ORDER BY observed_at, id"
                    )
                ]
                plan_rows = connection.execute(
                    """SELECT payload,status,available_at,last_error FROM jobs
                    WHERE kind=? AND status IN ('queued','running','blocked','dead')""",
                    (METRIC_JOB_KIND,),
                ).fetchall()

            plans: dict[tuple[str, str], dict[str, Any]] = {}
            for row in plan_rows:
                payload = json.loads(row["payload"] or "{}")
                key = (str(payload.get("candidate_id") or ""), str(payload.get("bvid") or ""))
                plans[key] = {
                    "status": row["status"],
                    "window": payload.get("window"),
                    "available_at": row["available_at"],
                    "last_error": row["last_error"],
                }

            snapshots_by_identity: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for snapshot in snapshots:
                key = (str(snapshot["candidate_id"]), str(snapshot["bvid"]))
                snapshots_by_identity.setdefault(key, []).append(snapshot)

            videos: list[dict[str, Any]] = []
            lifecycle_values: dict[str, list[int]] = {
                key: [] for key, _ in METRIC_WINDOWS
            }
            visible_count = 0
            total_views = 0
            covered_count = 0
            for candidate in published:
                metadata = candidate.get("metadata") or {}
                bvid = str(metadata.get("bilibili_bvid") or "")
                identity = (str(candidate["id"]), bvid)
                candidate_snapshots = sorted(
                    snapshots_by_identity.get(identity, []),
                    key=lambda item: (
                        window_order.get(str(item.get("window")), 999),
                        str(item.get("observed_at") or ""),
                    ),
                )
                if candidate_snapshots:
                    covered_count += 1
                visible_snapshots = [
                    item
                    for item in candidate_snapshots
                    if item.get("visibility") == "visible"
                    and item.get("views") is not None
                ]
                for item in visible_snapshots:
                    lifecycle_values.setdefault(str(item["window"]), []).append(
                        int(item["views"])
                    )
                latest = candidate_snapshots[-1] if candidate_snapshots else None
                latest_visible = visible_snapshots[-1] if visible_snapshots else None
                previous_visible = (
                    visible_snapshots[-2] if len(visible_snapshots) > 1 else None
                )
                if latest and latest.get("visibility") == "visible":
                    visible_count += 1
                if latest_visible:
                    total_views += int(latest_visible.get("views") or 0)
                intelligence = metadata.get("intelligence") or {}
                plan = plans.get(identity)
                status = (
                    str(latest.get("visibility"))
                    if latest
                    else (
                        "error"
                        if plan and plan.get("status") == "dead"
                        else ("scheduled" if plan else "not_collected")
                    )
                )
                videos.append(
                    {
                        "candidate_id": candidate["id"],
                        "bvid": bvid,
                        "title": (
                            intelligence.get("chinese_title")
                            or candidate.get("title")
                            or bvid
                        ),
                        "source_title": candidate.get("title") or "",
                        "thumbnail_url": candidate.get("thumbnail_url") or "",
                        "published_at": metadata.get("bilibili_published_at") or "",
                        "status": status,
                        "latest": latest_visible,
                        "latest_observation": latest,
                        "view_growth": (
                            int(latest_visible.get("views") or 0)
                            - int(previous_visible.get("views") or 0)
                            if latest_visible and previous_visible
                            else None
                        ),
                        "plan": plan,
                        "series": [
                            {
                                "window": item["window"],
                                "views": item["views"],
                                "visibility": item["visibility"],
                                "observed_at": item["observed_at"],
                            }
                            for item in candidate_snapshots
                        ],
                    }
                )

            lifecycle = []
            for window, minutes in METRIC_WINDOWS:
                values = lifecycle_values.get(window, [])
                lifecycle.append(
                    {
                        "window": window,
                        "minutes": minutes,
                        "samples": len(values),
                        "average_views": (
                            round(sum(values) / len(values)) if values else None
                        ),
                    }
                )
            scheduled_count = sum(
                1
                for video in videos
                if (video.get("plan") or {}).get("status")
                in {"queued", "running", "blocked"}
            )
            return {
                "schema_version": "playback-dashboard-v1",
                "summary": {
                    "published": len(published),
                    "covered": covered_count,
                    "scheduled": scheduled_count,
                    "visible": visible_count,
                    "not_visible": sum(
                        1 for video in videos if video["status"] == "not_visible"
                    ),
                    "total_views": total_views,
                    "coverage_rate": (
                        covered_count / len(published) if published else 0.0
                    ),
                },
                "windows": [key for key, _ in METRIC_WINDOWS],
                "lifecycle": lifecycle,
                "videos": videos,
            }

    def candidate_evidence_inventory(self) -> dict[str, Any]:
            """Load candidate-level evidence indexes without per-candidate queries."""
            with self.connect() as connection:
                prediction_candidate_ids = {
                    str(row["candidate_id"])
                    for row in connection.execute(
                        "SELECT DISTINCT candidate_id FROM predictions"
                    )
                }
                outcome_candidate_ids = {
                    str(row["candidate_id"])
                    for row in connection.execute(
                        "SELECT DISTINCT candidate_id FROM outcomes"
                    )
                }
                artifact_rows = connection.execute(
                    "SELECT candidate_id,kind FROM artifacts"
                ).fetchall()
            artifact_kinds_by_candidate: dict[str, set[str]] = {}
            for row in artifact_rows:
                artifact_kinds_by_candidate.setdefault(
                    str(row["candidate_id"]), set()
                ).add(str(row["kind"]))
            return {
                "prediction_candidate_ids": prediction_candidate_ids,
                "outcome_candidate_ids": outcome_candidate_ids,
                "artifact_kinds_by_candidate": artifact_kinds_by_candidate,
            }

    def training_rows(self) -> list[tuple[dict[str, Any], tuple[int, int, int]]]:
            with self.connect() as connection:
                rows = connection.execute(
                    """SELECT c.payload, o.views_12h, o.likes_12h, o.comments_12h
                    FROM candidates c JOIN outcomes o ON o.candidate_id=c.id"""
                ).fetchall()
            return [
                (json.loads(row["payload"]), (row["views_12h"], row["likes_12h"], row["comments_12h"]))
                for row in rows
            ]
