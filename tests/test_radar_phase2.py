from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from transfer_hub.radar import TrendRadarAdapter


class TrendRadarAdapterPhase2Test(unittest.TestCase):
    def test_official_schema_joins_platform_and_falls_back_to_mobile_url(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            database = root / "components/TrendRadar/output/news/2026-07-26.db"
            database.parent.mkdir(parents=True)
            connection = sqlite3.connect(database)
            connection.executescript(
                """
                CREATE TABLE platforms(
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL
                );
                CREATE TABLE news_items(
                    id INTEGER PRIMARY KEY,
                    title TEXT NOT NULL,
                    platform_id TEXT NOT NULL,
                    rank INTEGER NOT NULL,
                    url TEXT DEFAULT '',
                    mobile_url TEXT DEFAULT ''
                );
                INSERT INTO platforms VALUES('bilibili', '哔哩哔哩热搜');
                INSERT INTO news_items(title,platform_id,rank,url,mobile_url)
                VALUES('量子计算新进展','bilibili',3,'','https://m.example/quantum');
                """
            )
            connection.commit()
            connection.close()
            adapter = TrendRadarAdapter(
                root, "components/TrendRadar/output/news/**/*.db"
            )

            signals = adapter.fetch()
            status = adapter.status()

            self.assertEqual(signals[0]["source"], "哔哩哔哩热搜")
            self.assertEqual(signals[0]["url"], "https://m.example/quantum")
            self.assertEqual(signals[0]["rank"], 3)
            self.assertTrue(status["connected"])
            self.assertEqual(status["input_format"], "sqlite")
            self.assertTrue(status["schema"]["platform_join"])

    def test_nested_json_export_is_discovered_from_database_glob(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            export = root / "components/TrendRadar/output/news/2026-07-26.json"
            export.parent.mkdir(parents=True)
            export.write_text(
                json.dumps(
                    {
                        "weibo": {
                            "items": [
                                {
                                    "headline": "人工智能模型更新",
                                    "link": "https://example.com/ai",
                                    "position": "2",
                                }
                            ]
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            adapter = TrendRadarAdapter(
                root, "components/TrendRadar/output/news/**/*.db"
            )

            signals = adapter.fetch()

            self.assertEqual(signals[0]["source"], "weibo")
            self.assertEqual(signals[0]["title"], "人工智能模型更新")
            self.assertEqual(signals[0]["rank"], 2)
            self.assertEqual(adapter.status()["input_format"], "json")

    def test_newest_incompatible_file_is_diagnosed_and_previous_file_is_used(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "components/TrendRadar/output/news"
            output.mkdir(parents=True)
            compatible = output / "2026-07-25.db"
            connection = sqlite3.connect(compatible)
            connection.execute(
                "CREATE TABLE news(title TEXT,url TEXT,platform TEXT,rank INTEGER)"
            )
            connection.execute(
                "INSERT INTO news VALUES(?,?,?,?)",
                ("可用热点", "https://example.com/valid", "测试源", 1),
            )
            connection.commit()
            connection.close()
            incompatible = output / "2026-07-26.db"
            connection = sqlite3.connect(incompatible)
            connection.execute("CREATE TABLE metadata(key TEXT,value TEXT)")
            connection.commit()
            connection.close()
            os.utime(compatible, (1_000, 1_000))
            os.utime(incompatible, (2_000, 2_000))
            adapter = TrendRadarAdapter(
                root, "components/TrendRadar/output/news/**/*.db"
            )

            status = adapter.status()
            signals = adapter.fetch()

            self.assertTrue(status["connected"])
            self.assertEqual(Path(status["selected_input"]), compatible.resolve())
            self.assertTrue(any(str(incompatible) in item for item in status["diagnostics"]))
            self.assertEqual(signals[0]["title"], "可用热点")

    def test_incompatible_output_reports_safe_state_and_fetch_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / "components/TrendRadar/output/news"
            output.mkdir(parents=True)
            invalid = output / "invalid.json"
            invalid.write_text('{"version": 1}', encoding="utf-8")
            adapter = TrendRadarAdapter(
                root, "components/TrendRadar/output/news/**/*.db"
            )

            status = adapter.status()

            self.assertFalse(status["connected"])
            self.assertEqual(status["state"], "incompatible")
            self.assertIn("no recognizable", status["diagnostics"][0])
            with self.assertRaisesRegex(RuntimeError, "No compatible"):
                adapter.fetch()

    def test_fetch_limit_is_bounded(self) -> None:
        adapter = TrendRadarAdapter(Path("."), "**/*.db")
        with self.assertRaisesRegex(ValueError, "between 1 and 5000"):
            adapter.fetch(0)


if __name__ == "__main__":
    unittest.main()
