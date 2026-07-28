from __future__ import annotations

import faulthandler
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = PROJECT_ROOT / "work" / "dashboard-service.log"


def main() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = LOG_PATH.open("a", encoding="utf-8", buffering=1)
    sys.stdout = log
    sys.stderr = log
    faulthandler.enable(log)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    os.chdir(PROJECT_ROOT)
    print(
        f"\n[{datetime.now(timezone.utc).isoformat()}] "
        "starting transfer-hub dashboard service",
        flush=True,
    )

    import uvicorn

    uvicorn.run(
        "transfer_hub.api:app",
        host="127.0.0.1",
        port=8765,
        access_log=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()
