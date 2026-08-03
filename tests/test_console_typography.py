from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).parents[1]
CSS = ROOT / "src/transfer_hub/static/app.css"
HTML = ROOT / "src/transfer_hub/static/index.html"


def test_console_does_not_use_subnine_pixel_text() -> None:
    stylesheet = CSS.read_text(encoding="utf-8")
    declared_sizes = [
        float(value)
        for value in re.findall(
            r"font(?:-size)?\s*:[^;{}]*?(\d+(?:\.\d+)?)px",
            stylesheet,
        )
    ]

    assert declared_sizes
    assert min(declared_sizes) >= 9


def test_console_busts_cached_styles_after_readability_upgrade() -> None:
    html = HTML.read_text(encoding="utf-8")

    assert "/assets/app.css?v=29" in html
    assert "UI v39" in html
