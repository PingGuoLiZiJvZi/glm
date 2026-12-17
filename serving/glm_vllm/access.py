"""Adapt the Anthropic key header to vLLM's own bearer authentication."""
from starlette.datastructures import MutableHeaders
from starlette.responses import Response


class ApiAccess:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            path = scope["path"]
            if path.startswith("/v1/messages"):
                headers = MutableHeaders(scope=scope)
                if "x-api-key" in headers and "authorization" not in headers:
                    headers["authorization"] = "Bearer " + headers["x-api-key"]
            if not (path.startswith("/v1/") or path == "/health" or
                    (path == "/metrics" and scope["client"][0] == "127.0.0.1")):
                return await Response(status_code=404)(scope, receive, send)
        return await self.app(scope, receive, send)
