"""End-to-end test of the Groq runner against a local mock of the chat-completions API.
The mock answers generation requests with the template text for the supplied evidence and
extraction requests with the rule extractor's claims; it also returns one 429 and one
malformed reply to exercise the retry paths."""
import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from fairexp.explain import groq_run as G
from fairexp.explain import pipeline as P
from fairexp.explain.extract_rules import extract
from fairexp.explain.template import render

STATE = {"n": 0}


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        STATE["n"] += 1
        if STATE["n"] == 2:                                   # one rate-limit response
            self.send_response(429); self.send_header("retry-after", "0"); self.end_headers(); return
        sysmsg, user = body["messages"][0]["content"], body["messages"][1]["content"]
        if STATE["n"] == 4:
            content = "{not json"
        elif sysmsg.startswith(P.SYSTEM[:40]):
            ev = json.loads(user)
            e = {"title": ev["item"]["title"], "genres": ev["item"]["genres"].replace(", ", "|"),
                 "r_hat": ev["original_score"], "r_fair": ev["adjusted_score"],
                 "e_0": ev["reference_contribution"], **{f"e_{g}": v for g, v in ev["contributions"].items()}}
            content = json.dumps({"explanation": render(P.order_factors(e), ev["depth"])[0]})
        else:
            cl = [{"type": c["type"], "factor": c.get("factor"), "direction": c.get("direction"),
                   "value": c.get("value")} for c in extract(user)]
            content = json.dumps({"claims": cl})
        out = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)


def test_offline_run():
    srv = HTTPServer(("127.0.0.1", 0), Mock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/v1/chat/completions"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        evs = []
        for k in range(12):
            e = {"title": f"Movie {k} (1999)", "genres": "Drama|Comedy", "r_hat": 3.0 + 0.05 * k,
                 "e_PB": -0.03 - 0.01 * k, "e_IB": 0.02 * ((-1) ** k), "e_DB": 0.1 + 0.02 * k, "e_0": 0.002}
            e["r_fair"] = e["r_hat"] + e["e_0"] + e["e_PB"] + e["e_IB"] + e["e_DB"]
            evs.append(e)
        (tmp / "ev.jsonl").write_text("\n".join(json.dumps(e) for e in evs))
        args = ["--evidence", str(tmp / "ev.jsonl"), "--out", str(tmp / "o"), "--api-key", "test",
                "--url", url, "--rpm", "100000", "--validate-extractor", "5", "--extractor", "openai/gpt-oss-120b"]
        G.main(args + ["--workers", "8"])
        res = json.loads((tmp / "o" / "results_v2.json").read_text())
        for d in ("brief", "medium", "detailed"):
            assert res["table7"][d]["Statement-F1"] > 0.9, res["table7"][d]
        assert res["table9"]["Cohort-average evidence"]["Statement-F1"] < 0.2
        assert res["extractor_validation"]["claim_precision"] == 1.0
        calls_first = STATE["n"]
        G.main(args)                                           # second run is served from the cache
        assert STATE["n"] == calls_first
    srv.shutdown()




class Failing(BaseHTTPRequestHandler):
    """Every request fails the way a retired model or bad key does."""
    mode = "400"
    hits = 0

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        out = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    def do_GET(self):
        if Failing.mode == "401":
            return self._send(401, {"error": {"message": "Invalid API Key"}})
        self._send(200, {"data": [{"id": "openai/gpt-oss-120b"}, {"id": "llama-3.3-70b-versatile"}]})

    def do_POST(self):
        Failing.hits += 1
        self.rfile.read(int(self.headers["Content-Length"]))
        self._send(400, {"error": {"message": "The model has been decommissioned", "code": "model_decommissioned"}})


def _fail_run(mode, extra):
    Failing.mode, Failing.hits = mode, 0
    srv = HTTPServer(("127.0.0.1", 0), Failing)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/v1/chat/completions"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        e = {"title": "M (1999)", "genres": "Drama", "r_hat": 3.0, "e_PB": -0.03, "e_IB": 0.02, "e_DB": 0.1,
             "e_0": 0.002, "r_fair": 3.092}
        (tmp / "ev.jsonl").write_text("\n".join(json.dumps(e) for _ in range(20)))
        try:
            G.main(["--evidence", str(tmp / "ev.jsonl"), "--out", str(tmp / "o"), "--api-key", "x",
                    "--url", url, "--rpm", "100000"] + extra)
            raise AssertionError("run should have stopped")
        except SystemExit as err:
            msg = str(err)
    srv.shutdown()
    return msg, Failing.hits


def test_failures_stop_early():
    msg, hits = _fail_run("401", [])
    assert "rejected" in msg and hits == 0
    msg, hits = _fail_run("400", [])                         # generator not in the model list
    assert "not available" in msg and "['openai/gpt-oss-20b']" in msg and hits == 0
    msg, hits = _fail_run("400", ["--generator", "llama-3.3-70b-versatile"])   # listed but every call fails
    assert "decommissioned" in msg and hits == 1, (msg, hits)
    msg, hits = _fail_run("400", ["--generator", "llama-3.3-70b-versatile", "--no-preflight"])
    assert "in a row failed" in msg and hits == 5, (msg, hits)


class Flaky(BaseHTTPRequestHandler):
    """gpt-oss failure modes seen on Groq: the strict-schema request is rejected
    (output_parse_failed), JSON-object mode is rejected for generation (json_validate_failed),
    and without a response format the model answers in plain text or fenced JSON."""
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        out = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    def do_GET(self):
        self._send(200, {"data": [{"id": "openai/gpt-oss-20b"}, {"id": "openai/gpt-oss-120b"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        sysmsg, user = body["messages"][0]["content"], body["messages"][1]["content"]
        gen = sysmsg.startswith(P.SYSTEM[:40])
        rf = body.get("response_format", {}).get("type")
        if rf == "json_schema":
            return self._send(400, {"error": {"code": "output_parse_failed", "failed_generation": "Need JSON with e"}})
        if rf == "json_object" and gen:
            return self._send(400, {"error": {"code": "json_validate_failed", "failed_generation": ""}})
        if gen:
            ev = json.loads(user)
            e = {"title": ev["item"]["title"], "genres": ev["item"]["genres"].replace(", ", "|"),
                 "r_hat": ev["original_score"], "r_fair": ev["adjusted_score"],
                 "e_0": ev["reference_contribution"], **{f"e_{g}": v for g, v in ev["contributions"].items()}}
            content = render(P.order_factors(e), ev["depth"])[0]                  # plain text
        else:
            cl = [{"type": c["type"], "factor": c.get("factor"), "direction": c.get("direction"),
                   "value": c.get("value")} for c in extract(user)]
            content = "```json\n" + json.dumps({"claims": cl}) + "\n```"
        self._send(200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})


def test_retry_ladder_recovers():
    srv = HTTPServer(("127.0.0.1", 0), Flaky)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/v1/chat/completions"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        evs = []
        for k in range(4):
            e = {"title": f"Movie {k} (1999)", "genres": "Drama", "r_hat": 3.0, "e_PB": -0.03 - 0.01 * k,
                 "e_IB": 0.02, "e_DB": 0.1 + 0.02 * k, "e_0": 0.002}
            e["r_fair"] = e["r_hat"] + e["e_0"] + e["e_PB"] + e["e_IB"] + e["e_DB"]
            evs.append(e)
        (tmp / "ev.jsonl").write_text("\n".join(json.dumps(e) for e in evs))
        args = ["--evidence", str(tmp / "ev.jsonl"), "--out", str(tmp / "o"), "--api-key", "x", "--url", url,
                "--rpm", "100000", "--validate-extractor", "2"]
        G.main(args)
        res = json.loads((tmp / "o" / "results_v2.json").read_text())
        assert res["api"]["failures"] == 0, res["api"]
        fb = res["api"]["succeeded_after_fallback"]
        assert fb.get("no_format_t0.3", 0) > 0 and fb.get("json_object", 0) > 0, fb
        for d in ("brief", "medium", "detailed"):
            assert res["table7"][d]["Statement-F1"] > 0.9, res["table7"][d]
        G.main(args)                                        # resumed run reads fenced/plain replies from cache
        res2 = json.loads((tmp / "o" / "results_v2.json").read_text())
        assert res2["api"]["calls"] == 0 and res2["table7"] == res["table7"]
    srv.shutdown()


if __name__ == "__main__":
    test_offline_run(); print("offline Groq run passed")
    test_failures_stop_early(); print("failure handling passed")
    test_retry_ladder_recovers(); print("retry ladder passed")
