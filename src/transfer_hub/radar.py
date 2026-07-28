from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from .models import utc_now
from .storage import Store


class TrendRadarAdapter:
    """Consumes TrendRadar output through a read-only file boundary.

    TrendRadar remains a separately installed and executed GPL component.  This
    adapter only reads its SQLite/JSON output and deliberately imports no
    TrendRadar Python modules.
    """

    PROVIDER = "TrendRadar"
    REPOSITORY = "https://github.com/sansan0/TrendRadar"
    LICENSE = "GPL-3.0"
    BOUNDARY = "separate_process_read_only_files"
    INPUT_SUFFIXES = {".db", ".sqlite", ".sqlite3", ".json", ".jsonl"}
    TITLE_COLUMNS = ("title", "name", "headline", "text")
    URL_COLUMNS = ("url", "link", "href", "mobile_url")
    SOURCE_COLUMNS = (
        "platform",
        "source",
        "feed_name",
        "site",
        "platform_name",
        "platform_id",
    )
    RANK_COLUMNS = ("rank", "position", "order_num", "sort", "index")
    MAX_JSON_BYTES = 50 * 1024 * 1024

    def __init__(self, root: Path, database_glob: str):
        self.root = root
        self.database_glob = database_glob

    def status(self) -> dict[str, Any]:
        inputs = self._inputs()
        base = {
            "provider": self.PROVIDER,
            "repository": self.REPOSITORY,
            "license": self.LICENSE,
            "boundary": self.BOUNDARY,
            "configured_glob": self.database_glob,
            "files_seen": len(inputs),
            "latest_database": str(inputs[-1]) if inputs else "",
        }
        if not inputs:
            return {
                **base,
                "connected": False,
                "state": "missing",
                "selected_input": "",
                "input_format": "",
                "schema": {},
                "diagnostics": [
                    "No TrendRadar SQLite or JSON output matched the configured glob."
                ],
            }

        diagnostics: list[str] = []
        for source in reversed(inputs):
            try:
                signals, schema = self._read_input(source, limit=1)
                if not signals:
                    raise ValueError("input contained no usable trend signals")
                return {
                    **base,
                    "connected": True,
                    "state": "ready",
                    "selected_input": str(source),
                    "input_format": schema["format"],
                    "schema": schema,
                    "diagnostics": diagnostics,
                }
            except (OSError, ValueError, RuntimeError, sqlite3.DatabaseError) as exc:
                diagnostics.append(f"{source}: {exc}")
        return {
            **base,
            "connected": False,
            "state": "incompatible",
            "selected_input": "",
            "input_format": "",
            "schema": {},
            "diagnostics": diagnostics[:10],
        }

    def fetch(self, limit: int = 200) -> list[dict[str, Any]]:
        if not 1 <= limit <= 5000:
            raise ValueError("TrendRadar fetch limit must be between 1 and 5000")
        inputs = self._inputs()
        if not inputs:
            raise FileNotFoundError(
                "TrendRadar output not found. Install and run the separate component, "
                "then configure radar.database_glob for output/news/**/*.db (JSON and "
                "JSONL exports with the same path pattern are also detected)."
            )

        diagnostics: list[str] = []
        for source in reversed(inputs):
            try:
                signals, _ = self._read_input(source, limit)
                if not signals:
                    raise ValueError("input contained no usable trend signals")
                return signals
            except (OSError, ValueError, RuntimeError, sqlite3.DatabaseError) as exc:
                diagnostics.append(f"{source}: {exc}")
        raise RuntimeError(
            "No compatible TrendRadar output was readable. " + " | ".join(diagnostics[:10])
        )

    def _read_input(
        self, source: Path, limit: int
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        suffix = source.suffix.casefold()
        if suffix in {".db", ".sqlite", ".sqlite3"}:
            return self._read_sqlite(source, limit)
        if suffix in {".json", ".jsonl"}:
            return self._read_json(source, limit)
        raise ValueError(f"unsupported output format: {source.suffix or '<none>'}")

    def _read_sqlite(
        self, database: Path, limit: int
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA query_only=ON")
            spec = self._find_sqlite_source(connection)
            alias = "n"
            title_expr = self._column(alias, spec["title"])
            url_expr = self._coalesce_columns(alias, spec["urls"])
            rank_expr = (
                self._column(alias, spec["rank"]) if spec["rank"] else "NULL"
            )
            source_expr = "'TrendRadar'"
            join = ""
            if spec["platform_join"]:
                join = (
                    f" LEFT JOIN {self._quote('platforms')} p"
                    f" ON p.{self._quote(spec['platform_join']['id'])}"
                    f" = {self._column(alias, spec['platform_join']['foreign_key'])}"
                )
                source_expr = (
                    f"COALESCE(NULLIF(CAST(p.{self._quote(spec['platform_join']['name'])}"
                    " AS TEXT), ''), "
                    f"NULLIF(CAST({self._column(alias, spec['platform_join']['foreign_key'])}"
                    " AS TEXT), ''), 'TrendRadar')"
                )
            elif spec["source"]:
                source_expr = (
                    f"COALESCE(NULLIF(CAST({self._column(alias, spec['source'])}"
                    " AS TEXT), ''), 'TrendRadar')"
                )
            order = f" ORDER BY {rank_expr} ASC" if spec["rank"] else ""
            query = (
                f"SELECT {title_expr} AS _title, {url_expr} AS _url, "
                f"{source_expr} AS _source, {rank_expr} AS _rank "
                f"FROM {self._quote(spec['table'])} {alias}{join}"
                f"{order} LIMIT ?"
            )
            rows = connection.execute(query, (limit,)).fetchall()
        finally:
            connection.close()

        signals = []
        for index, row in enumerate(rows, start=1):
            data = dict(row)
            title = str(data.get("_title") or "").strip()
            url = str(data.get("_url") or "").strip()
            if not title or not url:
                continue
            signals.append(
                {
                    "source": str(data.get("_source") or "TrendRadar"),
                    "title": title,
                    "url": url,
                    "rank": self._rank_value(data.get("_rank"), index),
                    "raw": {
                        "input": str(database),
                        "table": spec["table"],
                        "row": data,
                    },
                }
            )
        return signals, {
            "format": "sqlite",
            "table": spec["table"],
            "title_column": spec["title"],
            "url_columns": spec["urls"],
            "source_column": spec["source"],
            "rank_column": spec["rank"],
            "platform_join": bool(spec["platform_join"]),
        }

    def _databases(self) -> list[Path]:
        return [
            path
            for path in self._inputs()
            if path.suffix.casefold() in {".db", ".sqlite", ".sqlite3"}
        ]

    def _inputs(self) -> list[Path]:
        patterns = {self.database_glob}
        if re.search(r"\.(?:db|sqlite3?|jsonl?)$", self.database_glob, flags=re.I):
            for suffix in (".json", ".jsonl"):
                patterns.add(
                    re.sub(
                        r"\.(?:db|sqlite3?|jsonl?)$",
                        suffix,
                        self.database_glob,
                        flags=re.I,
                    )
                )
        paths = {
            path.resolve()
            for pattern in patterns
            for path in self.root.glob(pattern)
            if path.is_file() and path.suffix.casefold() in self.INPUT_SUFFIXES
        }
        return sorted(
            paths,
            key=lambda path: path.stat().st_mtime,
        )

    @classmethod
    def _find_sqlite_source(
        cls, connection: sqlite3.Connection
    ) -> dict[str, Any]:
        candidates: list[dict[str, Any]] = []
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ):
            name = row["name"]
            if str(name).startswith("sqlite_"):
                continue
            columns = {
                str(item["name"]).casefold(): str(item["name"])
                for item in connection.execute(
                    f"PRAGMA table_info({cls._quote(name)})"
                )
            }
            title = cls._first(columns, *cls.TITLE_COLUMNS)
            urls = [
                columns[item] for item in cls.URL_COLUMNS if item in columns
            ]
            if not title or not urls:
                continue
            source = cls._first(columns, *cls.SOURCE_COLUMNS)
            rank = cls._first(columns, *cls.RANK_COLUMNS)
            platform_join = cls._platform_join(connection, columns)
            score = (
                (100 if str(name).casefold() == "news_items" else 0)
                + (10 if platform_join else 0)
                + (5 if rank else 0)
            )
            candidates.append(
                {
                    "table": str(name),
                    "title": title,
                    "urls": urls,
                    "source": source,
                    "rank": rank,
                    "platform_join": platform_join,
                    "score": score,
                }
            )
        if candidates:
            return max(candidates, key=lambda item: (item["score"], item["table"]))
        raise RuntimeError("TrendRadar database has no recognizable content table")

    @classmethod
    def _platform_join(
        cls, connection: sqlite3.Connection, content_columns: dict[str, str]
    ) -> dict[str, str] | None:
        foreign_key = content_columns.get("platform_id")
        if not foreign_key:
            return None
        table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='platforms'"
        ).fetchone()
        if not table:
            return None
        platform_columns = {
            str(item["name"]).casefold(): str(item["name"])
            for item in connection.execute(
                f"PRAGMA table_info({cls._quote('platforms')})"
            )
        }
        if "id" not in platform_columns or "name" not in platform_columns:
            return None
        return {
            "foreign_key": foreign_key,
            "id": platform_columns["id"],
            "name": platform_columns["name"],
        }

    def _read_json(
        self, source: Path, limit: int
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if source.stat().st_size > self.MAX_JSON_BYTES:
            raise ValueError(
                f"JSON output exceeds the {self.MAX_JSON_BYTES // (1024 * 1024)} MiB safety limit"
            )
        with source.open("r", encoding="utf-8-sig") as handle:
            if source.suffix.casefold() == ".jsonl":
                payload: Any = [
                    json.loads(line)
                    for line in handle
                    if line.strip()
                ]
            else:
                payload = json.load(handle)
        rows = list(self._walk_json(payload))
        if not rows and payload not in ([], {}):
            raise RuntimeError("JSON output has no recognizable title/URL items")
        signals = []
        for index, item in enumerate(rows[:limit], start=1):
            signals.append(
                {
                    "source": item["source"],
                    "title": item["title"],
                    "url": item["url"],
                    "rank": self._rank_value(item.get("rank"), index),
                    "raw": {"input": str(source), "row": item["raw"]},
                }
            )
        return signals, {
            "format": source.suffix.casefold().lstrip("."),
            "items_detected": len(rows),
        }

    def _walk_json(
        self, value: Any, inherited_source: str = "", depth: int = 0
    ):
        if depth > 10:
            return
        if isinstance(value, list):
            for item in value:
                yield from self._walk_json(item, inherited_source, depth + 1)
            return
        if not isinstance(value, dict):
            return

        folded = {str(key).casefold(): key for key in value}
        title = self._json_value(value, folded, self.TITLE_COLUMNS)
        url = self._json_value(value, folded, self.URL_COLUMNS)
        if title and url:
            source = (
                self._json_value(value, folded, self.SOURCE_COLUMNS)
                or inherited_source
                or self.PROVIDER
            )
            yield {
                "title": str(title).strip(),
                "url": str(url).strip(),
                "source": str(source).strip(),
                "rank": self._json_value(value, folded, self.RANK_COLUMNS),
                "raw": value,
            }
            return

        neutral_keys = {"data", "items", "news", "results", "list", "entries"}
        for key, nested in value.items():
            if not isinstance(nested, (list, dict)):
                continue
            key_text = str(key)
            child_source = (
                inherited_source
                if key_text.casefold() in neutral_keys
                else inherited_source or key_text
            )
            yield from self._walk_json(nested, child_source, depth + 1)

    @staticmethod
    def _json_value(
        value: dict[str, Any], folded: dict[str, Any], names: tuple[str, ...]
    ) -> Any:
        for name in names:
            if name in folded and value.get(folded[name]) not in (None, ""):
                return value[folded[name]]
        return None

    @staticmethod
    def _rank_value(value: Any, fallback: int) -> int:
        try:
            rank = int(value)
        except (TypeError, ValueError):
            return fallback
        return max(rank, 1)

    @staticmethod
    def _first(columns: dict[str, str], *names: str) -> str:
        return next((columns[name] for name in names if name in columns), "")

    @classmethod
    def _coalesce_columns(cls, alias: str, columns: list[str]) -> str:
        expressions = [
            f"NULLIF(CAST({cls._column(alias, column)} AS TEXT), '')"
            for column in columns
        ]
        if len(expressions) == 1:
            return expressions[0]
        return f"COALESCE({', '.join(expressions)})"

    @classmethod
    def _column(cls, alias: str, column: str) -> str:
        return f"{alias}.{cls._quote(column)}"

    @staticmethod
    def _quote(value: str) -> str:
        return '"' + value.replace('"', '""') + '"'


class HotTopicRadar:
    VERSION = "radar-v1"

    def __init__(self, store: Store, provider: TrendRadarAdapter):
        self.store = store
        self.provider = provider

    def scan(self, topics: list[str], limit: int = 100) -> dict[str, Any]:
        run_id = str(uuid.uuid4())
        self.store.create_radar_run(
            run_id, self.provider.PROVIDER, {"topics": topics, "version": self.VERSION}
        )
        try:
            signals = self.provider.fetch(limit=max(limit * 3, limit))
            ranked = self._rank(signals, topics)[:limit]
            for item in ranked:
                item["run_id"] = run_id
                self.store.upsert_radar_item(item)
            result = {
                "run_id": run_id,
                "provider": self.provider.PROVIDER,
                "signals_seen": len(signals),
                "selected": len(ranked),
                "topics": topics,
                "version": self.VERSION,
            }
            self.store.finish_radar_run(run_id, "succeeded", result)
            return result
        except Exception as exc:
            self.store.finish_radar_run(run_id, "failed", {"error": str(exc)})
            raise

    def _rank(
        self, signals: list[dict[str, Any]], topics: list[str]
    ) -> list[dict[str, Any]]:
        topic_pairs = [
            (topic, self._normalize(topic)) for topic in topics if topic.strip()
        ]
        output = []
        seen: set[str] = set()
        for signal in signals:
            fingerprint = self._normalize(signal["title"])
            if not fingerprint or fingerprint in seen:
                continue
            seen.add(fingerprint)
            matched = [
                topic for topic, normalized in topic_pairs
                if normalized and normalized in fingerprint
            ]
            rank = max(int(signal.get("rank") or 100), 1)
            position_score = 1 / (1 + (rank - 1) * 0.12)
            relevance = min(len(matched) * 0.18, 0.45)
            hot_score = round(min(position_score * 0.7 + relevance + 0.05, 1), 4)
            stable_id = hashlib.sha256(signal["url"].encode("utf-8")).hexdigest()[:24]
            output.append(
                {
                    "id": stable_id,
                    "source": signal["source"],
                    "title": signal["title"],
                    "url": signal["url"],
                    "rank": rank,
                    "hot_score": hot_score,
                    "topics": matched,
                    "payload": {"provider_payload": signal.get("raw", {})},
                    "discovered_at": utc_now(),
                }
            )
        return sorted(output, key=lambda item: (-item["hot_score"], item["rank"]))

    @staticmethod
    def _normalize(value: str) -> str:
        return re.sub(r"\W+", "", value.casefold(), flags=re.UNICODE)
