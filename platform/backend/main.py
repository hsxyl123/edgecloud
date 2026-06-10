"""Management backend that exposes aggregate health and proxies task logs."""

import os
import time

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware


load_dotenv(override=True)

APP_STARTED_AT = time.time()
CLOUD_API_URL = os.getenv("CLOUD_API_URL", "http://localhost:8000").rstrip("/")

app = FastAPI(title="边云协同管理平台后端", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

internal_session = requests.Session()
internal_session.trust_env = False


def cloud_request(method: str, endpoint: str, **kwargs):
    try:
        response = internal_session.request(
            method,
            f"{CLOUD_API_URL}{endpoint}",
            timeout=kwargs.pop("timeout", 8),
            **kwargs,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        raise HTTPException(status_code=503, detail=f"云端 API 不可用: {exc}") from exc


@app.get("/")
async def root():
    return {"service": "边云协同管理平台后端", "status": "running", "version": "2.0.0"}


@app.get("/api/health")
async def health():
    return {"status": "online", "uptime_seconds": round(time.time() - APP_STARTED_AT, 1)}


@app.get("/api/system/status")
async def system_status():
    result = {
        "platform": "online",
        "platform_uptime_seconds": round(time.time() - APP_STARTED_AT, 1),
        "cloud_api": "offline",
        "cloud": None,
    }
    try:
        cloud = cloud_request("GET", "/api/status", timeout=3)
        result["cloud_api"] = cloud.get("status", "online")
        result["cloud"] = cloud
    except HTTPException as exc:
        result["cloud_error"] = exc.detail
    return result


@app.get("/api/logs")
async def get_logs(limit: int = 100, log_type: str | None = None):
    params = {"limit": limit}
    if log_type:
        params["log_type"] = log_type
    return cloud_request("GET", "/api/logs", params=params)


@app.delete("/api/logs")
async def clear_logs():
    return cloud_request("DELETE", "/api/logs")


@app.get("/api/tasks")
async def get_tasks(limit: int = 50):
    return cloud_request("GET", "/api/tasks", params={"limit": limit})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=os.getenv("PLATFORM_API_HOST", "0.0.0.0"),
        port=int(os.getenv("PLATFORM_API_PORT", "9000")),
    )
