from __future__ import annotations

import datetime as dt
import os
import runpy
import traceback
from pathlib import Path
from typing import Any, Dict, Tuple

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
APP_ROOT = Path(__file__).resolve().parent
DEFAULT_STRATEGY_PATH = "strategies/multi_tf_micro_pullback_v2_live.py"


def now_ist() -> str:
    return dt.datetime.now(tz=IST).strftime("%Y-%m-%d %H:%M:%S")


def resolve_strategy_path() -> Path:
    raw = os.getenv("STRATEGY_PATH", DEFAULT_STRATEGY_PATH).strip()
    path = Path(raw)
    if not path.is_absolute():
        path = APP_ROOT / path
    return path.resolve()


def run_strategy_once() -> Tuple[int, Dict[str, Any]]:
    strategy_path = resolve_strategy_path()
    if not strategy_path.exists():
        return 1, {
            "status": "error",
            "timestamp_ist": now_ist(),
            "error": f"strategy file not found: {strategy_path}",
        }

    client_id = os.getenv("DHAN_CLIENT_ID", "").strip()
    access_token = os.getenv("DHAN_ACCESS_TOKEN", "").strip()
    if not client_id or not access_token:
        return 1, {
            "status": "error",
            "timestamp_ist": now_ist(),
            "error": "Missing DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN in environment",
        }

    started_at = now_ist()
    try:
        # Inject Dhan creds the same way Dhan Cloud does (module globals).
        runpy.run_path(
            str(strategy_path),
            run_name="__main__",
            init_globals={
                "DHAN_CLIENT_ID": client_id,
                "DHAN_ACCESS_TOKEN": access_token,
            },
        )
        return 0, {
            "status": "ok",
            "started_at_ist": started_at,
            "finished_at_ist": now_ist(),
            "strategy_path": str(strategy_path),
        }
    except Exception as exc:  # pragma: no cover
        return 1, {
            "status": "error",
            "started_at_ist": started_at,
            "finished_at_ist": now_ist(),
            "strategy_path": str(strategy_path),
            "error": str(exc),
            "traceback": traceback.format_exc(limit=20),
        }

