"""Exercise the synthetic benchmark and its JSON output using local transports."""

from contextlib import contextmanager
import json
from math import isfinite
import socket
from socketserver import TCPServer
import sys

import pytest

from eval import workflow_trace_overhead as benchmark
from eval.equivalence_trace import Receiver
from recon.workflow.checkpoint import NODES
from test_tracing import coarse_trace_clock


pytestmark = pytest.mark.usefixtures("coarse_trace_clock")


def _assert_timing(timing):
    assert set(timing) == {"median_ms", "p95_ms"}
    assert all(type(value) is float and isfinite(value) for value in timing.values())


def _assert_mode(mode, repetitions, *, overhead):
    assert set(mode) == {"repetitions", "median_ms", "p95_ms"} | ({"overhead"} if overhead else set())
    assert type(mode["repetitions"]) is int and mode["repetitions"] == repetitions
    _assert_timing({name: mode[name] for name in ("median_ms", "p95_ms")})
    if overhead:
        _assert_timing(mode["overhead"])


def _assert_report(report, repetitions):
    assert set(report) == {"environment", "synthetic_nodes", "warmup_per_mode", "results",
                           "fake_receiver_components"}
    environment = report["environment"]
    assert set(environment) == {"os", "python", "cpu", "logical_cpus"}
    assert all(type(environment[name]) is str for name in ("os", "python", "cpu"))
    assert environment["logical_cpus"] is None or type(environment["logical_cpus"]) is int
    assert report["synthetic_nodes"] == list(NODES)
    assert type(report["warmup_per_mode"]) is int and report["warmup_per_mode"] == benchmark._WARMUP
    assert set(report["results"]) == {"off", "fake_receiver", "loopback"}
    _assert_mode(report["results"]["off"], repetitions, overhead=False)
    _assert_mode(report["results"]["fake_receiver"], repetitions, overhead=True)
    components = report["fake_receiver_components"]
    names = {"privacy_scan", "validation", "span_creation"}
    assert set(components) == names | {"repetitions"}
    assert type(components["repetitions"]) is int and components["repetitions"] == repetitions
    for name in names:
        _assert_timing(components[name])


@pytest.fixture
def no_sockets(monkeypatch, no_external_network):
    def forbid(*args, **kwargs):
        pytest.fail("the in-process benchmark must not use sockets")

    monkeypatch.setattr(socket.socket, "connect", forbid)
    monkeypatch.setattr(socket, "getaddrinfo", forbid)


def test_cli_reports_all_modes_and_components(monkeypatch, capsys, no_sockets):
    received = []
    receivers = []

    class LocalReceiver(Receiver):
        def create_run(self, **payload):
            super().create_run(**payload)
            received.append(payload["name"])

    def factory(**options):
        receiver = LocalReceiver(**options)
        receivers.append(receiver)
        return receiver

    @contextmanager
    def loopback():
        yield factory, received

    repetitions = 2
    monkeypatch.setattr(benchmark, "_loopback", loopback)
    monkeypatch.setattr(sys, "argv", ["workflow_trace_overhead", "--repetitions", str(repetitions)])
    benchmark.main()

    report = json.loads(capsys.readouterr().out)
    _assert_report(report, repetitions)
    _assert_mode(report["results"]["loopback"], repetitions, overhead=True)
    assert len(receivers) == report["warmup_per_mode"] + repetitions
    assert all(receiver.closed for receiver in receivers)
    assert all([run["name"] for run in receiver.runs] == ["run", *NODES] for receiver in receivers)


def test_bind_denied_preserves_other_measurements(monkeypatch, no_sockets):
    attempted_addresses = []

    def deny_bind(server):
        attempted_addresses.append(server.server_address)
        raise PermissionError("synthetic loopback bind denial")

    monkeypatch.setattr(TCPServer, "server_bind", deny_bind)
    report = benchmark.measure(1)

    _assert_report(report, 1)
    assert attempted_addresses == [("127.0.0.1", 0)]
    assert report["results"]["loopback"] == {"status": "not_run", "reason": "loopback_bind_denied"}


def test_benchmark_sends_over_loopback_only(monkeypatch, no_external_network):
    resolve = socket.getaddrinfo
    addresses = []

    def loopback_only(host, port, family=0, type=0, proto=0, flags=0):
        assert host == "127.0.0.1"
        assert type == socket.SOCK_STREAM
        addresses.append((host, port))
        return resolve(host, port, family, type, proto, flags | socket.AI_NUMERICHOST)

    monkeypatch.setattr(socket, "getaddrinfo", loopback_only)
    report = benchmark.measure(1)
    loopback = report["results"]["loopback"]
    if loopback == {"status": "not_run", "reason": "loopback_bind_denied"}:
        pytest.skip("loopback listener is unavailable")

    _assert_mode(loopback, 1, overhead=True)
    assert addresses
    assert len(set(addresses)) == 1
