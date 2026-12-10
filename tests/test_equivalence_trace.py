"""Synthetic script-level observation comparison."""
import json
import logging
import os

import pytest

from eval import equivalence_trace as trace
from eval import equivalence as eq
from recon import notion_normalize


@pytest.fixture
def checkout_out(tmp_path, monkeypatch):
    checkout = tmp_path / 'checkout'
    checkout.mkdir()
    out = checkout / 'out'
    monkeypatch.setattr(eq, 'ROOT', checkout)
    monkeypatch.setattr(notion_normalize, 'OUT_ROOT', out)
    return out


@pytest.mark.parametrize('fallback_logging', [False, True])
def test_four_modes_success_and_failure(checkout_out, monkeypatch, fallback_logging,
                                       no_external_network):
    if fallback_logging:
        monkeypatch.setattr(logging.getLogger('recon.proposals'), 'propagate', False)
    monkeypatch.setenv('LANGSMITH_TRACING', 'true')
    monkeypatch.setenv('LANGCHAIN_TRACING_V2', 'true')
    environment = dict(os.environ)
    report = trace.compare_trace(checkout_out / 'comparison', loopback=False)
    assert dict(os.environ) == environment
    assert report['status'] == 'equal'
    assert report['network_calls'] == 0
    assert {c['case'] for c in report['cases']} == {'success', 'draft_incomplete'}
    for case in report['cases']:
        assert len(case['modes']) == 4
        assert all(mode['equal'] for mode in case['modes'])
        assert all(mode['trace_valid'] for mode in case['modes'])
        assert [mode['received_runs'] for mode in case['modes']] == [0, 2, 0, 0]
        assert case['modes'][0]['exit_code'] == (0 if case['case'] == 'success' else 1)
    assert report['payloads'] == 4
    for case in report['cases']:
        on = next(mode for mode in case['modes'] if mode['mode'] == 'on')
        assert {run['step'] for run in on['trace_outputs']} == {'run', 'freshness'}
        for run in on['trace_outputs']:
            assert run['calls'] == (1 if case['case'] == 'success' else 0)
            assert run['completion_attempts'] == run['calls']
            assert run['anthropic_requests'] == 0
            if case['case'] == 'draft_incomplete':
                assert run['error_code'] == 'draft_incomplete'
    assert report['inputs']
    assert 'Synthetic policy' not in json.dumps(report)
    for path in checkout_out.rglob('*'):
        assert not path.is_symlink()
        if path.is_file():
            data = path.read_bytes()
            data.decode('utf-8')
            assert b'\r' not in data


def test_trace_cli_dispatch(checkout_out, monkeypatch, capsys):
    monkeypatch.setattr(trace, 'loopback_check', lambda: {'status': 'send_failed'})
    assert eq.main(['--step', 'trace', '--out', str(checkout_out / 'report')]) == 0
    assert capsys.readouterr().out == 'equivalence: equal\n'


def test_checkout_fixture_preserves_input_boundary(checkout_out, tmp_path):
    inside = eq.output_path(checkout_out / 'comparison' / 'inputs')
    inside.mkdir(parents=True)
    assert eq.input_path(inside) == inside
    outside = tmp_path / 'outside-checkout'
    outside.mkdir()
    with pytest.raises(ValueError, match='^invalid_path$'):
        eq.input_path(outside)


@pytest.mark.parametrize('damage', ['empty', 'missing_child', 'wrong_parent', 'wrong_trace',
                                    'duplicate', 'bad_count', 'off_received', 'no_key_received'])
def test_mode_validation_requires_received_tree(damage):
    receiver = trace.Receiver()
    tracer = trace.make_tracer('langsmith', client_factory=receiver.factory,
                              environ={'LANGSMITH_API_KEY': 'synthetic-key'})
    with tracer.span('freshness'):
        tracer.count_call()
    tracer.close()
    assert trace._mode_valid(({}, '', '', 0), {}, receiver, 'success', 'on')
    mode = 'on'
    if damage == 'empty':
        receiver.runs.clear()
    elif damage == 'missing_child':
        receiver.runs.pop()
    elif damage == 'wrong_parent':
        receiver.runs[1]['parent_run_id'] = 'unrelated'
    elif damage == 'wrong_trace':
        receiver.runs[1]['trace_id'] = 'unrelated'
    elif damage == 'duplicate':
        receiver.runs[1] = receiver.runs[0]
    elif damage == 'bad_count':
        receiver.runs[1]['outputs']['calls'] = 999
    else:
        mode = 'off' if damage == 'off_received' else 'no_key'
        receiver.created = False
    assert not trace._mode_valid(({}, '', '', 0), {}, receiver, 'success', mode)


def test_silent_receiver_cannot_pass_on_mode(checkout_out, monkeypatch):
    class Silent(trace.Receiver):
        def create_run(self, **payload):
            if self.broken:
                return super().create_run(**payload)
    monkeypatch.setattr(trace, 'Receiver', Silent)
    report = trace.compare_trace(checkout_out / 'silent', loopback=False)
    assert report['status'] == 'different'
    assert report['real_langsmith'] == 'not_run'


def test_e1509_trace_cli_observation_ambiguity_is_fail_closed(checkout_out, monkeypatch, capsys):
    from recon.snapshot import ObservationAmbiguous
    destination = checkout_out / 'ambiguity'
    destination.mkdir(parents=True)
    previous = {'report.json': b'previous json\n', 'report.md': b'previous markdown\n'}
    for name, content in previous.items():
        (destination / name).write_bytes(content)
    def ambiguous(*args, **kwargs):
        raise ObservationAmbiguous()
    monkeypatch.setattr(trace, 'compare_trace', ambiguous)
    assert eq.main(['--step', 'trace', '--out', str(destination)]) == 2
    captured = capsys.readouterr()
    assert captured.out == '' and captured.err == 'observation_ambiguous\n'
    assert all((destination / name).read_bytes() == content for name, content in previous.items())


def test_e1509_trace_cli_policy_error_creates_no_report(checkout_out, monkeypatch, capsys):
    from recon.access import KnowledgePolicyError
    def refused(*args, **kwargs):
        raise KnowledgePolicyError('replay_assumption_not_allowed')
    monkeypatch.setattr(trace, 'compare_trace', refused)
    destination = checkout_out / 'policy'
    assert eq.main(['--step', 'trace', '--out', str(destination)]) == 2
    captured = capsys.readouterr()
    assert captured.out == '' and captured.err == 'replay_assumption_not_allowed\n'
    assert not (destination / 'report.json').exists()
    assert not (destination / 'report.md').exists()
