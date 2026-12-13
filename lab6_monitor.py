"""Отдельный FastAPI-сервис мониторинга ЛР6: состояние API, текстовые события и график."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import httpx
import matplotlib.pyplot as plt
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports/LAB6"
MAIN_SERVICE = os.getenv("LAB6_SERVICE_URL", "http://127.0.0.1:8766")
HISTORY = OUT / "monitor_history.jsonl"
LOG = OUT / "monitoring.log"
PLOT = OUT / "monitoring.png"

plt.switch_backend("Agg")

app = FastAPI(title="LAB6 separate monitoring service")


def load_history():
    if not HISTORY.exists():
        return []
    return [json.loads(row) for row in HISTORY.read_text(encoding="utf-8").splitlines() if row]


def draw_history(records):
    if not records:
        return
    xs = list(range(1, len(records) + 1))
    successes = [r.get("successful", 0) for r in records]
    failures = [r.get("unexpected_failures", 0) for r in records]
    plt.figure(figsize=(7.2, 3.6))
    plt.plot(xs, successes, marker="o", label="HTTP success")
    plt.plot(xs, failures, marker="x", label="Unexpected failures")
    plt.xlabel("Monitor snapshot")
    plt.ylabel("Requests (cumulative)")
    plt.title("LAB6 service metrics and switch snapshots")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT, dpi=120)
    plt.close()


def record_snapshot(record):
    OUT.mkdir(parents=True, exist_ok=True)
    with HISTORY.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
    line = (
        f"{record['time']} service={record['service']} active={record.get('active')} "
        f"successful={record.get('successful', 0)} "
        f"unexpected_failures={record.get('unexpected_failures', 0)}"
    )
    with LOG.open("a", encoding="utf-8") as file:
        file.write(line + "\n")
    draw_history(load_history())
    return record


@app.get("/health")
def monitor_health():
    try:
        with httpx.Client(timeout=1, trust_env=False) as client:
            ok = client.get(MAIN_SERVICE + "/health").status_code == 200
    except httpx.HTTPError:
        ok = False
    return {"monitor": "ok", "service_online": ok}


@app.post("/capture")
def capture():
    try:
        with httpx.Client(timeout=4, trust_env=False) as client:
            health = client.get(MAIN_SERVICE + "/health")
            metrics = client.get(MAIN_SERVICE + "/metrics")
            models = client.get(MAIN_SERVICE + "/models")
            for response in (health, metrics, models):
                response.raise_for_status()
    except httpx.HTTPError as error:
        return record_snapshot(
            {
                "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "service": "down",
                "detail": str(error),
                "active": None,
            }
        )
    stats = metrics.json()
    registry = models.json()
    return record_snapshot(
        {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "service": health.json()["status"],
            "active": stats["active"],
            "successful": stats["successful"],
            "requests": stats["requests"],
            "unexpected_failures": stats["unexpected_failures"],
            "validation_rejections": stats["validation_rejections"],
            "versions": {k: m["status"] for k, m in registry["versions"].items()},
        }
    )


@app.get("/state")
def state():
    records = load_history()
    if not records:
        raise HTTPException(404, detail="No monitoring snapshots yet. POST /capture first")
    return {"snapshots": len(records), "latest": records[-1]}


@app.get("/plot.png")
def plot():
    if not PLOT.exists():
        raise HTTPException(404, detail="No graph yet. POST /capture first")
    return FileResponse(PLOT, media_type="image/png")
