"""Split dev proxy: serve local static UI while forwarding /api/* and /ws to a remote GPU backend."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import inspect
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse, urlunparse

from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
import httpx
import websockets
from websockets.exceptions import ConnectionClosed

from neural_scope import __version__

STATIC_DIR = Path(__file__).parent / "static"


def normalize_upstream_urls(upstream_url: str, api_token: str | None = None) -> tuple[str, str]:
    """Normalize a user-supplied upstream URL into (http_base, ws_url)."""
    raw = upstream_url.strip().rstrip("/")
    if not raw:
        raise ValueError("Upstream backend URL must not be empty.")
    if "://" not in raw:
        raw = f"http://{raw}"

    parsed = urlparse(raw)
    if parsed.scheme in ("ws", "wss"):
        http_scheme = "https" if parsed.scheme == "wss" else "http"
        ws_scheme = parsed.scheme
    elif parsed.scheme in ("http", "https"):
        http_scheme = parsed.scheme
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
    else:
        raise ValueError(f"Unsupported upstream scheme: {parsed.scheme!r}")

    if not parsed.netloc:
        raise ValueError(f"Invalid upstream URL (missing host): {upstream_url!r}")

    base_path = parsed.path.rstrip("/")
    if base_path.endswith("/ws"):
        base_path = base_path[:-3]

    http_base = urlunparse((http_scheme, parsed.netloc, base_path, "", "", ""))
    ws_query = urlencode({"token": api_token}) if api_token else ""
    ws_url = urlunparse((ws_scheme, parsed.netloc, f"{base_path}/ws", "", ws_query, ""))
    return http_base, ws_url


def _safe_static_file(rel_path: str) -> Path | None:
    """Resolve a relative path strictly inside STATIC_DIR."""
    root = STATIC_DIR.resolve()
    candidate = (root / rel_path).resolve()
    if candidate == root or root not in candidate.parents:
        return None
    if not candidate.is_file():
        return None
    return candidate


def _ws_connect_kwargs(api_token: str | None) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "max_size": None,
        "max_queue": 4,
        "ping_interval": 20,
        "ping_timeout": 60,
        "open_timeout": 15,
        "compression": None,
    }
    if api_token:
        sig = inspect.signature(websockets.connect)
        if "additional_headers" in sig.parameters:
            kwargs["additional_headers"] = {"X-Neural-Scope-Token": api_token}
        elif "extra_headers" in sig.parameters:
            kwargs["extra_headers"] = {"X-Neural-Scope-Token": api_token}
    return kwargs


def create_proxy_app(
    upstream_url: str,
    *,
    api_token: str | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    """Create a FastAPI app that serves local static assets and proxies /api + /ws to upstream."""
    token_secret = api_token.strip() if api_token and api_token.strip() else None
    http_base, ws_url = normalize_upstream_urls(upstream_url, api_token=token_secret)
    assets_dir = (static_dir or STATIC_DIR).resolve()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Long read timeout so POST /api/models/load can download multi-GB weights without timing out.
        timeout = httpx.Timeout(connect=10.0, read=1800.0, write=60.0, pool=10.0)
        async with httpx.AsyncClient(base_url=http_base, timeout=timeout) as client:
            app.state.http_client = client
            yield

    app = FastAPI(title="Neural Scope (Proxy)", version=__version__, lifespan=lifespan)
    app.state.proxy_upstream = http_base
    app.state.proxy_ws_url = ws_url

    no_cache_headers = {"Cache-Control": "no-store, max-age=0"}

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(assets_dir / "index.html", headers=no_cache_headers)

    @app.get("/static/{rel_path:path}")
    async def static_asset(rel_path: str) -> Response:
        root = assets_dir
        candidate = (root / rel_path).resolve()
        if candidate == root or root not in candidate.parents or not candidate.is_file():
            return Response(status_code=404, content="Not found")
        return FileResponse(candidate, headers=no_cache_headers)

    @app.get("/api/proxy-status")
    async def api_proxy_status(request: Request) -> dict[str, Any]:
        client: httpx.AsyncClient = request.app.state.http_client
        try:
            resp = await client.get("/api/health", timeout=5.0)
            upstream_health: Any = resp.json() if resp.status_code == 200 else {"status_code": resp.status_code}
            ok = resp.status_code == 200
        except Exception as exc:  # noqa: BLE001
            upstream_health = {"error": str(exc)}
            ok = False
        return {
            "mode": "proxy",
            "ok": ok,
            "upstream": http_base,
            "upstream_health": upstream_health,
        }

    @app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def proxy_api(path: str, request: Request) -> Response:
        client: httpx.AsyncClient = request.app.state.http_client
        headers: dict[str, str] = {}
        content_type = request.headers.get("content-type")
        if content_type:
            headers["content-type"] = content_type
        if token_secret:
            headers["X-Neural-Scope-Token"] = token_secret
        else:
            for passthrough in ("authorization", "x-neural-scope-token"):
                val = request.headers.get(passthrough)
                if val:
                    headers[passthrough] = val

        body = await request.body()
        params = list(request.query_params.multi_items())
        try:
            upstream_resp = await client.request(
                request.method,
                f"/api/{path}",
                params=params,
                headers=headers,
                content=body if body else None,
            )
        except httpx.RequestError as exc:
            return Response(
                content=f'{{"detail":"Upstream backend unreachable ({http_base}): {exc}"}}',
                status_code=502,
                media_type="application/json",
            )

        out_headers: dict[str, str] = {}
        resp_ct = upstream_resp.headers.get("content-type")
        if resp_ct:
            out_headers["content-type"] = resp_ct
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            headers=out_headers,
        )

    @app.websocket("/ws")
    async def proxy_ws(client_ws: WebSocket) -> None:
        await client_ws.accept()
        target_ws_url = ws_url
        client_token = client_ws.query_params.get("token")
        if not token_secret and client_token:
            sep = "&" if "?" in target_ws_url else "?"
            target_ws_url = f"{target_ws_url}{sep}{urlencode({'token': client_token})}"

        try:
            async with websockets.connect(
                target_ws_url, **_ws_connect_kwargs(token_secret or client_token)
            ) as upstream_ws:

                async def _client_to_upstream() -> None:
                    try:
                        while True:
                            msg = await client_ws.receive()
                            msg_type = msg.get("type")
                            if msg_type == "websocket.disconnect":
                                break
                            text = msg.get("text")
                            data = msg.get("bytes")
                            if text is not None:
                                await upstream_ws.send(text)
                            elif data is not None:
                                await upstream_ws.send(data)
                    except (WebSocketDisconnect, ConnectionClosed):
                        pass

                async def _upstream_to_client() -> None:
                    import json

                    try:
                        async for message in upstream_ws:
                            if isinstance(message, bytes):
                                await client_ws.send_bytes(message)
                            else:
                                if '"models_catalog"' in message:
                                    try:
                                        parsed = json.loads(message)
                                        if parsed.get("type") == "models_catalog":
                                            parsed["proxy"] = {
                                                "mode": "proxy",
                                                "upstream": http_base,
                                            }
                                            message = json.dumps(parsed)
                                    except Exception:  # noqa: BLE001
                                        pass
                                await client_ws.send_text(message)
                    except (WebSocketDisconnect, ConnectionClosed):
                        pass

                t_c2u = asyncio.create_task(_client_to_upstream())
                t_u2c = asyncio.create_task(_upstream_to_client())
                done, pending = await asyncio.wait(
                    {t_c2u, t_u2c}, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, *done, return_exceptions=True)
        except Exception as exc:  # noqa: BLE001
            try:
                await client_ws.send_json(
                    {
                        "type": "error",
                        "message": f"Remote backend WebSocket error ({http_base}): {exc}",
                    }
                )
            except Exception:  # noqa: BLE001
                pass
        finally:
            try:
                await client_ws.close()
            except Exception:  # noqa: BLE001
                pass

    return app
