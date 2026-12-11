from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any, Callable
from urllib.parse import urlparse

from soda_carb.ammonia_feed.contracts import TowerSample, WindowSpec
from soda_carb.column_ledger.contracts import (
    LedgerConflictError,
    StaleVersionRejectedError,
)
from soda_carb.crystal_accum.contracts import VersionMismatchError
from soda_carb.pipeline import SodaCarbPipeline

RouteHandler = Callable[[dict[str, Any]], tuple[int, dict[str, Any]]]


class SodaCarbApp:
    """In-process HTTP dispatcher and stdlib ThreadingHTTPServer host for soda_carb."""

    def __init__(self, pipeline: SodaCarbPipeline) -> None:
        self.pipeline = pipeline
        self._routes: dict[tuple[str, str], RouteHandler] = {
            ("GET", "/healthz"): self._handle_healthz,
            ("GET", "/routes"): self._handle_routes,
            ("GET", "/v1/versions/current"): self._handle_current_version,
            ("GET", "/v1/quarantine"): self._handle_quarantine,
            ("POST", "/v1/towers/ingest"): self._handle_ingest,
            ("POST", "/v1/towers/reconcile"): self._handle_reconcile,
            ("POST", "/v1/towers/retest"): self._handle_retest,
            ("POST", "/v1/towers/retract"): self._handle_retract,
        }

    def route_specs(self) -> list[dict[str, str]]:
        return [
            {"method": method, "path": path}
            for method, path in sorted(self._routes.keys())
        ]

    def dispatch(
        self,
        method: str,
        path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        clean_path = urlparse(path).path.rstrip("/") or "/"
        verb = method.upper()
        handler = self._routes.get((verb, clean_path))
        if handler is None:
            return HTTPStatus.NOT_FOUND, {
                "error": f"route not found: {verb} {clean_path}",
                "code": "ROUTE_NOT_FOUND",
            }
        payload: dict[str, Any] = {}
        if body_bytes:
            try:
                decoded = json.loads(body_bytes.decode("utf-8"))
                if not isinstance(decoded, dict):
                    return HTTPStatus.BAD_REQUEST, {
                        "error": "JSON body must be an object",
                        "code": "INVALID_BODY",
                    }
                payload = decoded
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return HTTPStatus.BAD_REQUEST, {
                    "error": f"invalid JSON payload: {exc}",
                    "code": "INVALID_JSON",
                }
        try:
            return handler(payload)
        except (KeyError, TypeError, ValueError, VersionMismatchError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "VALIDATION_ERROR"}
        except StaleVersionRejectedError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "STALE_VERSION_REJECTED"}
        except LedgerConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "LEDGER_CONFLICT"}
        except LookupError as exc:
            return HTTPStatus.NOT_FOUND, {"error": str(exc), "code": "NOT_FOUND"}

    def _handle_healthz(self, _payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return HTTPStatus.OK, self.pipeline.health_summary()

    def _handle_routes(self, _payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return HTTPStatus.OK, {"routes": self.route_specs()}

    def _handle_current_version(self, _payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        rule = self.pipeline.ledger.get_active_version()
        return HTTPStatus.OK, rule.to_dict()

    def _handle_quarantine(self, _payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        records = self.pipeline.ledger.list_quarantine(limit=50)
        return HTTPStatus.OK, {"count": len(records), "items": [r.to_dict() for r in records]}

    def _handle_ingest(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_id = str(payload["batch_id"])
        window = WindowSpec(
            window_start_ts=int(payload["window_start_ts"]),
            window_end_ts=int(payload["window_end_ts"]),
        )
        samples = self.pipeline.feed.parse_payload_samples(payload["samples"])
        micro_size = int(payload.get("micro_batch_size", 4))
        version_id = payload.get("version_id")
        result = self.pipeline.process_batch(
            batch_id=batch_id,
            samples=samples,
            window=window,
            micro_batch_size=micro_size,
            version_id=str(version_id) if version_id is not None else None,
        )
        return HTTPStatus.OK, result

    def _handle_reconcile(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        # Preferred mode: reconcile from the readings each batch actually
        # adopted (duplicate uids collapsed, prospective retests reflected),
        # so the report cannot count submissions that were never booked.
        batch_ids = payload.get("batch_ids")
        if batch_ids is not None:
            if not isinstance(batch_ids, list) or not batch_ids:
                raise ValueError("batch_ids must be a non-empty list when provided")
            window = (
                WindowSpec(
                    window_start_ts=int(payload["window_start_ts"]),
                    window_end_ts=int(payload["window_end_ts"]),
                )
                if "window_start_ts" in payload and "window_end_ts" in payload
                else None
            )
            report = self.pipeline.reconcile_adopted(
                batch_ids=[str(bid) for bid in batch_ids],
                window=window,
            )
            return HTTPStatus.OK, report

        window = WindowSpec(
            window_start_ts=int(payload["window_start_ts"]),
            window_end_ts=int(payload["window_end_ts"]),
        )
        samples = self.pipeline.feed.parse_payload_samples(payload["samples"])
        version_id = payload.get("version_id")
        report = self.pipeline.probe.reconcile_batch(
            samples=samples,
            window=window,
            version_id=str(version_id) if version_id is not None else None,
        )
        return HTTPStatus.OK, report.to_dict()

    def _handle_retest(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        self.pipeline.retest_guard.validate_request_fields(payload)
        batch_id = str(payload["batch_id"])
        retest = TowerSample.from_dict(payload)
        version_id = payload.get("version_id")
        result = self.pipeline.submit_retest(
            retest=retest,
            batch_id=batch_id,
            version_id=str(version_id) if version_id is not None else None,
        )
        return HTTPStatus.OK, result

    def _handle_retract(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        shard_tag = str(payload["shard_tag"])
        reason = str(payload.get("reason", "operator_retraction"))
        result = self.pipeline.retract_shard(shard_tag=shard_tag, reason=reason)
        return HTTPStatus.OK, result


def create_http_server(
    app: SodaCarbApp,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    class SodaTowerHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self._serve_request("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._serve_request("POST")

        def _serve_request(self, method: str) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = app.dispatch(method, self.path, body)
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), SodaTowerHandler)
