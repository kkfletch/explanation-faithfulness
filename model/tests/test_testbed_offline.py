"""End-to-end test of testbed_run.py + testbed_analyze.py against a local mock of the Groq API.
Extraction is answered by the testbed's rule-based extractor (exact on template texts), the
judge with evidence grades against the evidence, and the second extractor's first request is
rejected the way a reasoning model can reject JSON mode, to exercise the request adaptation."""
import json
import re
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TESTBED = Path(__file__).resolve().parents[2] / "testbed"
sys.path.insert(0, str(TESTBED))
from testbed.extract_rules import extract as rule_extract  # noqa: E402

from fairexp.explain import groq_run as G  # noqa: E402
from fairexp.explain import testbed_analyze as A  # noqa: E402
from fairexp.explain import testbed_run as T  # noqa: E402
from fairexp.explain.claims import score  # noqa: E402

STATE = {"qwen_rejected": 0, "posts": 0, "qwen_posts": 0, "qwen_429": 0}


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        out = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    def do_GET(self):
        self._send(200, {"data": [{"id": m} for m in (T.EXTRACTOR_A, T.EXTRACTOR_B, T.JUDGE)]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        STATE["posts"] += 1
        sysmsg, user = body["messages"][0]["content"], body["messages"][1]["content"]
        if body["model"].startswith("qwen/"):
            STATE["qwen_posts"] += 1
            if 20 < STATE["qwen_posts"] <= 60 and STATE["qwen_posts"] % 2 == 0:   # a burst of rate limiting
                STATE["qwen_429"] += 1
                self.send_response(429); self.send_header("retry-after", "0"); self.send_header("Content-Length", "0")
                self.end_headers(); return
        if body["model"].startswith("qwen/") and "reasoning_format" not in body:
            STATE["qwen_rejected"] += 1
            return self._send(400, {"error": {"message": "response_format json_schema is not supported with reasoning_format=raw; use reasoning_format hidden",
                                              "type": "invalid_request_error"}})
        if sysmsg == G.EXT_SYSTEM_V2:
            cl = [{"type": c["type"], "factor": c.get("factor"), "direction": c.get("direction"), "value": c.get("value")}
                  for c in rule_extract(user)]
            content = json.dumps({"claims": cl})
            if body["model"].startswith("qwen/"):
                content = "```json\n" + content + "\n```"
        elif sysmsg == T.JUDGE_NOEV_SYSTEM:
            content = json.dumps({"score": 4})
        elif sysmsg == T.JUDGE_EV_SYSTEM:
            ev = json.loads(re.search(r"Evidence: (\{.*?\})\n\nExplanation: ", user, re.S).group(1))
            text = user.split("\n\nExplanation: ", 1)[1]
            c = {k.split()[0]: v for k, v in ev["contributions"].items()}
            pair = {"e_PB": c["PB"], "e_IB": c["IB"], "e_DB": c["DB"], "e_0": ev["reference_term"],
                    "r_hat": ev["original_score"], "r_fair": ev["adjusted_score"]}
            from fairexp.explain import pipeline as P
            depth = {"1": "brief", "2": "medium", "3": "detailed"}[re.search(r"top (\d)", ev["explanation_was_asked_for"]).group(1)]
            op = P.order_factors(pair)
            op["top1"], op["top2"], op["top3"] = ev["factors_by_absolute_size"]
            op["net"] = ev["net_change"]
            f1 = score(rule_extract(text), op, depth)["f1"]
            content = json.dumps({"score": 5 if f1 > 0.99 else 2})
        elif sysmsg == T.RUBRIC_SYSTEM:
            content = json.dumps({"names_factor": True, "states_effect": True, "links_to_score": True})
        else:
            return self._send(400, {"error": {"message": "unexpected system prompt"}})
        self._send(200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})


def test_testbed_offline():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}/v1/chat/completions"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        base = ["--testbed", str(TESTBED / "out"), "--dataset", "ml1m", "--out", str(tmp), "--pairs", "6",
                "--api-key", "x", "--url", url, "--rpm", "100000", "--workers", "8"]
        T.main(base + ["--check"])
        T.main(base)
        df = __import__("pandas").read_csv(tmp / "ml1m" / "scores.csv")
        assert len(df) == 6 * 3 * 8
        assert (df.ext_a_exact == 1).all() and (df.ext_b_exact == 1).all()          # rule extractor is exact
        assert ((df.sf1_a - df.oracle_f1).abs() < 1e-9).all() and ((df.sf1_b - df.oracle_f1).abs() < 1e-9).all()
        assert STATE["qwen_rejected"] <= 1 + 8, STATE          # --check once, then at most one per worker in flight
        run = json.loads((tmp / "ml1m" / "run.json").read_text())
        assert run["api"]["request_adaptations"][T.EXTRACTOR_B] == {"reasoning_format": "hidden"}
        assert run["api"]["failures"] == 0 and run["api"]["succeeded_after_fallback"] == {}, run["api"]
        assert run["api"]["rate_limited_responses"] >= 1 and STATE["qwen_429"] >= 1, (run["api"], STATE)
        # faithful texts: ROUGE-L 1 on C0, FASC 1 on C0/C0p, judge-with-evidence 5 on C0/C0p
        assert (df[df.condition == "C0"].rouge_l == 1).all()
        assert (df[df.condition.isin(["C0", "C0p"])].fasc == 1).all()
        assert (df[df.condition.isin(["C0", "C0p"])].judge_with_evidence == 5).all(), df[df.judge_with_evidence < 5][["text_id"]]
        posts = STATE["posts"]
        T.main(base)                                                                  # resumed run: all from cache
        assert STATE["posts"] == posts
        A.main(["--results", str(tmp), "--boot", "50"])
        det = __import__("pandas").read_csv(tmp / "analysis" / "detection.csv")
        sf = det[(det.column == "sf1_a") & det.corruption.str.match(r"C\d")]
        assert (sf.auroc > 0.99).all(), sf                                            # exact extractor: perfect detection
        baa = det[(det.column == "baa") & det.corruption.str.startswith("C1")]
        assert baa.auroc.iloc[0] < 0.75                                               # keywords are blind to a sign flip
        try:
            import matplotlib  # noqa: F401
            assert (tmp / "analysis" / "detection_heatmap.png").exists()
        except ImportError:
            print("matplotlib not installed: heatmap skipped (pip install matplotlib to get it)")
    srv.shutdown()


if __name__ == "__main__":
    test_testbed_offline(); print("testbed offline run passed")
