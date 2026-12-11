"""Standard-library ThreadingHTTPServer and socket-free API dispatcher."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from alginate_gel_viscosity.alginate_wal_ledger import (
    BatchKeyConflictError,
    OptimisticGenerationConflictError,
    RollbackError,
)
from alginate_gel_viscosity.gel_parity_suite import generate_synthetic_vat_batch
from alginate_gel_viscosity.kelp_vat_ingest import VatTelemetryReading
from alginate_gel_viscosity.pipeline import AlginateViscosityPipeline
from alginate_gel_viscosity.polymer_grad_accum import GenerationFenceError
from alginate_gel_viscosity.syneresis_gate import RecipeGenerationFenceError

ROUTE_TABLE: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and active generation"},
    {"method": "GET", "path": "/routes", "description": "List supported HTTP routes"},
    {"method": "POST", "path": "/api/v1/vats/commit", "description": "Commit micro-batch vat telemetry"},
    {"method": "GET", "path": "/api/v1/vats/state", "description": "Inspect active generation and weights"},
    {"method": "POST", "path": "/api/v1/vats/rollback", "description": "Roll back generation and fence state"},
    {"method": "POST", "path": "/api/v1/vats/parity", "description": "Run six-mode numerical parity audit"},
)


class AlginateApiDispatcher:
    """Socket-free JSON request dispatcher directly testable without network sockets."""

    def __init__(self, pipeline: AlginateViscosityPipeline) -> None:
        self._pipeline = pipeline

    def _decode_json(self, body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        parsed = json.loads(body.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request payload must be an object")
        return parsed

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        """Route an HTTP request and return (status_code, json_payload)."""
        path = urlparse(raw_path).path.rstrip("/") or "/"
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                state = self._pipeline.get_state()
                return (
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "service": "alginate_gel_viscosity",
                        "generation": state["generation"],
                        "journal_mode": state["journal_mode"],
                    },
                )

            if verb == "GET" and path == "/routes":
                return (HTTPStatus.OK, {"routes": list(ROUTE_TABLE)})

            if verb == "GET" and path == "/api/v1/vats/state":
                return (HTTPStatus.OK, self._pipeline.get_state())

            if verb == "POST" and path == "/api/v1/vats/commit":
                payload = self._decode_json(body)
                batch_key = str(payload.get("batch_key", "")).strip()
                if not batch_key:
                    return (HTTPStatus.BAD_REQUEST, {"error": "batch_key is required"})
                raw_rows = payload.get("readings", [])
                if not isinstance(raw_rows, list):
                    return (HTTPStatus.BAD_REQUEST, {"error": "readings must be a list"})
                readings = [VatTelemetryReading.from_dict(r) for r in raw_rows]
                exp_gen = payload.get("expected_generation")
                cutoff_ts = payload.get("cutoff_ts")
                apply_step = bool(payload.get("apply_step", True))
                result = self._pipeline.commit_batch(
                    batch_key=batch_key,
                    readings=readings,
                    expected_generation=None if exp_gen is None else int(exp_gen),
                    cutoff_ts=None if cutoff_ts is None else float(cutoff_ts),
                    apply_step=apply_step,
                )
                return (HTTPStatus.OK, result)

            if verb == "POST" and path == "/api/v1/vats/rollback":
                payload = self._decode_json(body)
                if "target_generation" not in payload:
                    return (HTTPStatus.BAD_REQUEST, {"error": "target_generation is required"})
                target_gen = int(payload["target_generation"])
                result = self._pipeline.rollback(target_gen)
                return (HTTPStatus.OK, result)

            if verb == "POST" and path == "/api/v1/vats/parity":
                payload = self._decode_json(body)
                raw_rows = payload.get("readings")
                if raw_rows:
                    readings = [VatTelemetryReading.from_dict(r) for r in raw_rows]
                else:
                    count = int(payload.get("count", 36))
                    seed = int(payload.get("seed", 1516))
                    readings = generate_synthetic_vat_batch(count=count, seed=seed)
                cutoff_ts = payload.get("cutoff_ts")
                report = self._pipeline.run_parity_check(
                    readings,
                    cutoff_ts=None if cutoff_ts is None else float(cutoff_ts),
                )
                return (HTTPStatus.OK, report.to_dict())

            return (HTTPStatus.NOT_FOUND, {"error": f"route not found: {verb} {path}"})

        except (
            BatchKeyConflictError,
            OptimisticGenerationConflictError,
            GenerationFenceError,
            RecipeGenerationFenceError,
        ) as exc:
            return (HTTPStatus.CONFLICT, {"error": str(exc)})
        except (ValueError, KeyError, json.JSONDecodeError, RollbackError) as exc:
            return (HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def create_http_server(
    host: str,
    port: int,
    pipeline: AlginateViscosityPipeline,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given pipeline instance."""
    dispatcher = AlginateApiDispatcher(pipeline)

    class _AlginateRequestHandler(BaseHTTPRequestHandler):
        def _handle(self) -> None:
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b""
            status, payload = dispatcher.dispatch(self.command, self.path, raw_body)
            encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            self._handle()

        def do_POST(self) -> None:  # noqa: N802
            self._handle()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _AlginateRequestHandler)
