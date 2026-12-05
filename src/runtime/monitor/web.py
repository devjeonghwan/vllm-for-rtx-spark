"""Local telemetry transport for the desktop Monitor."""
import asyncio
from contextlib import asynccontextmanager
import hashlib
import ipaddress
import os
import secrets

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse

from .state import Monitor
from ...version import PROJECT_VERSION

PROTOCOL = 1


async def local_only(request: Request):
    try:
        local = request.client is not None and ipaddress.ip_address(request.client.host).is_loopback
    except ValueError:
        local = False
    if (not local or request.url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or "origin" in request.headers or "sec-fetch-site" in request.headers):
        raise HTTPException(403, "Desktop Monitor connections only")


def install_monitor(app, args, engine):
    if getattr(app.state, "rtx_spark_monitor", None) is not None:
        return app.state.rtx_spark_monitor
    monitor = Monitor(engine, args, version=PROJECT_VERSION)
    app.state.rtx_spark_monitor = monitor
    token = os.environ.get("RTX_SPARK_MONITOR_TOKEN", "")
    identity = hashlib.sha256(token.encode()).hexdigest() if token else None
    router = APIRouter(prefix="/monitor/api", dependencies=[Depends(local_only)], include_in_schema=False)

    def response(data):
        return JSONResponse(data, headers={"Cache-Control": "no-store"})

    def authorize(request):
        if token and not secrets.compare_digest(token, request.headers.get("x-monitor-token", "")):
            raise HTTPException(403, "Monitor session mismatch")

    @router.get("/session")
    async def session():
        return response({"protocol": PROTOCOL, "session": identity})

    @router.get("/state")
    async def state(request: Request):
        authorize(request)
        return response(monitor.snapshot())

    @router.get("/requests/{key}")
    async def detail(key: int, request: Request):
        authorize(request)
        row = monitor.rows.get(key)
        if row is None:
            raise HTTPException(404, "Request no longer retained")
        return response(monitor.public_row(row, detail=True))

    @router.post("/stop")
    async def stop(request: Request):
        if not token:
            raise HTTPException(403, "Only the launching Monitor can stop this server")
        authorize(request)
        if monitor.shutdown is None:
            raise HTTPException(503, "Server is still starting")
        asyncio.get_running_loop().call_later(0.1, monitor.shutdown)
        return response({"stopping": True})

    app.include_router(router)
    original_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        try:
            async with original_lifespan(application) as lifetime:
                yield lifetime
        finally:
            monitor.close()

    app.router.lifespan_context = lifespan
    return monitor
