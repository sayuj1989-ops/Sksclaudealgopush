from __future__ import annotations

from flask import Flask, jsonify

from strategy_executor import now_ist, run_strategy_once

app = Flask(__name__)


@app.get("/")
def root():
    return jsonify(
        {
            "service": "strategy-runner",
            "status": "ok",
            "timestamp_ist": now_ist(),
            "routes": ["/healthz", "/run"],
        }
    )


@app.get("/healthz")
def healthz():
    return jsonify({"status": "ok", "timestamp_ist": now_ist()})


@app.post("/run")
def run():
    code, payload = run_strategy_once()
    return jsonify(payload), (200 if code == 0 else 500)

