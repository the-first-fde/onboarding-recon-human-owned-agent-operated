"""Measure the evaluation workflow with synthetic inputs and local receivers."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import ceil
import os
from pathlib import Path
from socketserver import TCPServer
import platform
import statistics
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter
from unittest.mock import patch

from eval.equivalence_trace import Receiver
from recon.access import AccessPolicy
from recon.clock import KST
from recon.collectors import MockCollector
from recon.drafter import CachedClient, PROMPT_VERSION, build_draft_context
from recon.knowledge import KnowledgeBase, KnowledgeDoc
from recon import tracing
from recon.tracing import _client_factory, make_tracer
from recon.workflow.graph import WorkflowDeps, run_signal
from recon.workflow.observe import WORKFLOW_PROFILE


def _fixture(root):
    mock = root / "data" / "mock"
    cache_dir = mock / "llm_cache"
    cache_dir.mkdir(parents=True)
    policy = AccessPolicy(frozenset({("gmail", "received")}))
    as_of = datetime(2026, 11, 18, 18, tzinfo=KST)
    case = {"case_id": "synthetic-case", "name": "Synthetic Person", "confirmed_on": "2026-11-01",
            "start_on": "2026-11-02", "career": False, "laptop": False,
            "first_office_day": "2026-11-02", "leader": "Synthetic Lead"}
    event = {"ref": "synthetic-signal", "channel": "gmail", "kind": "received", "ts": as_of.isoformat()}
    (mock / "cases.json").write_text(json.dumps([case]), encoding="utf-8", newline="\n")
    (mock / "events.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8", newline="\n")
    for filename in ("distractors.jsonl", "checklist.jsonl"):
        (mock / filename).write_text("", encoding="utf-8", newline="\n")
    common = dict(version="v1", source="synthetic", access_scope="llm_allowed",
                  observed_at=as_of - timedelta(days=2), observed_basis="synthetic fixture",
                  observed_kind="observed", observed_precision="second")
    template = KnowledgeDoc(
        id="onboarding-checklist", kind="template", title="Synthetic template",
        path=root / "template.md", effective_from=as_of.date() - timedelta(days=1),
        item_ids=("ON-01",),
        body="## Synthetic section\n| ID | 항목 | 담당 |\n| --- | --- | --- |\n| ON-01 | Setup | HR |\n",
        **common,
    )
    source = KnowledgeDoc(id="sample-policy", kind="policy", title="Synthetic policy",
                          path=root / "policy.md", effective_from=as_of.date(),
                          body="Synthetic policy requires safer setup.", item_ids=(), **common)
    system, user = build_draft_context(source, template, as_of=as_of)
    model = CachedClient(None, cache_dir).model
    encoded = json.dumps([model, PROMPT_VERSION, system, user], ensure_ascii=False).encode("utf-8")
    key = sha256(encoded).hexdigest()
    response = {"drafts": [{"item_id": "ON-01", "section": None, "op": "modify",
                            "proposed": "Use safer setup.", "quote": source.body,
                            "check": {"method": "field_contains", "item_id": "ON-01",
                                      "fields": {"항목": "Use safer setup."}, "expect_present": None,
                                      "keywords": [], "version": None, "text": None}}]}
    (cache_dir / f"{key}.json").write_text(
        json.dumps({"model": model, "prompt_version": PROMPT_VERSION, "response": json.dumps(response)}),
        encoding="utf-8", newline="\n",
    )
    deps = WorkflowDeps(
        collector=MockCollector(mock, policy=policy),
        rules={}, rules_version="synthetic", kb=KnowledgeBase((template, source)),
        policy=policy, decisions={}, llm_cache_dir=cache_dir,
    )
    request = {"run_id": "synthetic-workflow", "mode": "evaluation",
               "as_of": as_of, "signal_ref": "synthetic-signal"}
    return request, deps


@contextmanager
def _loopback():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            payload = json.loads(body)
            if self.path != "/runs" or payload["session_name"] != "recon-v2-workflow":
                self.send_error(400)
                return
            received.append(payload["name"])
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    class LocalServer(ThreadingHTTPServer):
        def server_bind(self):
            # Avoid HTTPServer's reverse DNS lookup, even on the loopback address.
            TCPServer.server_bind(self)  # NOSONAR - loopback-only measurement server; HTTPS is not applicable
            self.server_name, self.server_port = self.server_address

    try:
        server = LocalServer(("127.0.0.1", 0), Handler)
    except PermissionError:
        yield None
        return
    with server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"

            def factory(**options):
                options["api_urls"] = {url: "synthetic-key"}
                return _client_factory(**options)

            yield factory, received
        finally:
            server.shutdown()
            thread.join()


def _summary(samples):
    ordered = sorted(samples)
    return {"median_ms": round(statistics.median(samples), 3),
            "p95_ms": round(ordered[ceil(len(samples) * 0.95) - 1], 3)}


_WARMUP = 5


def _sample(mode, request, deps, baseline, expected, loopback=None):
    receiver = None
    if mode == "fake_receiver":
        receiver = Receiver()
        factory = receiver.factory
    elif mode == "loopback":
        factory, received = loopback
        received.clear()

    started = perf_counter()
    tracer = None if mode == "off" else make_tracer(
        "langsmith", profile=WORKFLOW_PROFILE, client_factory=factory,
        environ={"LANGSMITH_API_KEY": "synthetic-key"},
    )
    result = run_signal(request, deps, tracer=tracer)
    elapsed_ms = (perf_counter() - started) * 1000
    if result != baseline:
        raise RuntimeError("observed workflow result diverged")
    if receiver is not None and [run["name"] for run in receiver.runs] != expected:
        raise RuntimeError("fake receiver did not receive expected spans")
    if mode == "loopback" and received != expected:
        raise RuntimeError("loopback did not receive expected spans")
    return elapsed_ms


def _components(repetitions, request, deps, baseline, expected):
    """Time trace components in a separate pass so the main timings stay uninstrumented."""
    latest = {}
    samples = {name: [] for name in ("privacy_scan", "validation", "span_creation")}

    def timed(name, function):
        def call(*args, **kwargs):
            privacy_before = latest["privacy_scan"]
            started = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                elapsed_ms = (perf_counter() - started) * 1000
                if name != "privacy_scan":
                    elapsed_ms -= latest["privacy_scan"] - privacy_before
                latest[name] += max(0, elapsed_ms)
        return call

    tracer = tracing.LangSmithTracer
    with (patch.object(tracing, "check_model_input", timed("privacy_scan", tracing.check_model_input)),
          patch.object(tracer, "_validated_records", timed("validation", tracer._validated_records)),
          patch.object(tracer, "_new_span", timed("span_creation", tracer._new_span))):
        for repetition in range(_WARMUP + repetitions):
            latest = dict.fromkeys(samples, 0.0)
            _sample("fake_receiver", request, deps, baseline, expected)
            if repetition >= _WARMUP:
                for name, value in latest.items():
                    samples[name].append(value)
    return {"repetitions": repetitions, **{name: _summary(values) for name, values in samples.items()}}


def measure(repetitions):
    with TemporaryDirectory(prefix="workflow-trace-") as temporary, _loopback() as loopback:
        request, deps = _fixture(Path(temporary))
        baseline = run_signal(request, deps)
        steps = [step.node for step in baseline.state.steps]
        if "draft" not in steps:
            raise RuntimeError("synthetic workflow did not reach the draft node")
        expected = ["run", *steps]
        modes = {"off": [], "fake_receiver": [], "loopback": []}
        active = tuple(mode for mode in modes if mode != "loopback" or loopback is not None)
        for repetition in range(_WARMUP + repetitions):
            order = active if repetition % 2 == 0 else reversed(active)
            for mode in order:
                elapsed_ms = _sample(mode, request, deps, baseline, expected, loopback)
                if repetition >= _WARMUP:
                    modes[mode].append(elapsed_ms)
        components = _components(repetitions, request, deps, baseline, expected)
    report = {}
    for mode, samples in modes.items():
        if not samples:
            report[mode] = {"status": "not_run", "reason": "loopback_bind_denied"}
            continue
        report[mode] = {"repetitions": len(samples), **_summary(samples)}
        if mode != "off":
            report[mode]["overhead"] = _summary(
                [on - off for on, off in zip(samples, modes["off"], strict=True)])
    return {"environment": {"os": platform.platform(), "python": platform.python_version(),
                            "cpu": platform.processor() or platform.machine(),
                            "logical_cpus": os.cpu_count()},
            "synthetic_nodes": steps, "warmup_per_mode": _WARMUP, "results": report,
            "fake_receiver_components": components}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=50)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    print(json.dumps(measure(args.repetitions), indent=2))


if __name__ == "__main__":
    main()
