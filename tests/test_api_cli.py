"""Integration tests for HTTP API dispatcher, ephemeral server smoke, and CLI."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from urllib.request import urlopen

from alginate_gel_viscosity.cli import main as cli_main
from alginate_gel_viscosity.gel_parity_suite import generate_synthetic_vat_batch
from alginate_gel_viscosity.http_api import AlginateApiDispatcher, create_http_server
from alginate_gel_viscosity.pipeline import AlginateViscosityPipeline


class TestApiAndCli(unittest.TestCase):
    """Verify socket-free HTTP dispatch, ephemeral port smoke test, and CLI subcommands."""

    def setUp(self) -> None:
        self.pipeline = AlginateViscosityPipeline()
        self.dispatcher = AlginateApiDispatcher(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_direct_healthz_and_routes_dispatch(self) -> None:
        status, health = self.dispatcher.dispatch("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["generation"], 0)

        r_status, routes = self.dispatcher.dispatch("GET", "/routes")
        self.assertEqual(r_status, 200)
        paths = {entry["path"] for entry in routes["routes"]}
        self.assertIn("/api/v1/vats/commit", paths)
        self.assertIn("/api/v1/vats/rollback", paths)
        self.assertIn("/api/v1/vats/parity", paths)

    def test_commit_idempotency_state_and_rollback_via_dispatcher(self) -> None:
        rows = [r.to_dict() for r in generate_synthetic_vat_batch(count=16, seed=10)]
        body1 = json.dumps({"batch_key": "API-B1", "expected_generation": 0, "readings": rows}).encode()
        st1, res1 = self.dispatcher.dispatch("POST", "/api/v1/vats/commit", body1)
        self.assertEqual(st1, 200)
        self.assertEqual(res1["generation"], 1)
        self.assertFalse(res1["idempotent_replay"])

        # Idempotent replay
        st_rep, res_rep = self.dispatcher.dispatch("POST", "/api/v1/vats/commit", body1)
        self.assertEqual(st_rep, 200)
        self.assertTrue(res_rep["idempotent_replay"])

        # State query
        st_s, state = self.dispatcher.dispatch("GET", "/api/v1/vats/state")
        self.assertEqual(st_s, 200)
        self.assertEqual(state["generation"], 1)

        # Rollback to generation 0
        rb_body = json.dumps({"target_generation": 0}).encode()
        st_rb, rb = self.dispatcher.dispatch("POST", "/api/v1/vats/rollback", rb_body)
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb["target_generation"], 0)
        self.assertEqual(rb["staged_samples_after_wipe"], 0)

    def test_conflict_and_validation_errors_return_proper_http_codes(self) -> None:
        rows_a = [r.to_dict() for r in generate_synthetic_vat_batch(count=8, seed=1)]
        rows_b = [r.to_dict() for r in generate_synthetic_vat_batch(count=8, seed=2)]
        self.dispatcher.dispatch(
            "POST", "/api/v1/vats/commit",
            json.dumps({"batch_key": "KEY-1", "expected_generation": 0, "readings": rows_a}).encode(),
        )
        st_conf, _ = self.dispatcher.dispatch(
            "POST", "/api/v1/vats/commit",
            json.dumps({"batch_key": "KEY-1", "expected_generation": 1, "readings": rows_b}).encode(),
        )
        self.assertEqual(st_conf, 409)

        st_bad, _ = self.dispatcher.dispatch("POST", "/api/v1/vats/rollback", b"{}")
        self.assertEqual(st_bad, 400)

        st_nf, _ = self.dispatcher.dispatch("GET", "/api/v1/unknown")
        self.assertEqual(st_nf, 404)

    def test_parity_endpoint_direct_dispatch(self) -> None:
        body = json.dumps({"count": 24, "seed": 1516}).encode()
        status, report = self.dispatcher.dispatch("POST", "/api/v1/vats/parity", body)
        self.assertEqual(status, 200)
        self.assertTrue(report["all_bit_identical"])
        self.assertEqual(len(report["outcomes"]), 6)

    def test_ephemeral_port_http_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_cli_demo_and_bench_subcommands(self) -> None:
        buf_demo = io.StringIO()
        with contextlib.redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo", "--count", "20", "--seed", "1516"])
        self.assertEqual(rc_demo, 0)
        demo_doc = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_doc["six_mode_parity_ok"])

        buf_bench = io.StringIO()
        with contextlib.redirect_stdout(buf_bench):
            rc_bench = cli_main(["bench", "--items", "60", "--batches", "6", "--seed", "1516"])
        self.assertEqual(rc_bench, 0)
        bench_doc = json.loads(buf_bench.getvalue())
        self.assertEqual(bench_doc["items_processed"], 60)
        self.assertGreater(bench_doc["peak_memory_kib"], 0.0)

    def test_cli_fault_replay_subcommand(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertTrue(doc["passed"])
        self.assertTrue(doc["rollback_fenced_ok"])


if __name__ == "__main__":
    unittest.main()
