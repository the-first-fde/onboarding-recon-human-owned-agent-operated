"""E8-25 observation comparison using generated synthetic inputs only."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from datetime import date, datetime
from io import StringIO
import json
from pathlib import Path
import shutil
import tempfile

import yaml

from eval.equivalence import (_atomic_text, build_synthetic_snapshots, output_path,
                              text_hash)
from recon.access import FailClosedError, default_access_policy
from recon.drafter import DRAFT_MODEL, PROMPT_VERSION, build_draft_context
from recon.judge import KST
from recon.knowledge import KnowledgeDoc, KnowledgePolicyError
from recon.notion_live import write_policy_state
from recon.output import FreshnessFile, FreshnessSummary, freshness_path, write_json
from recon.tracing import PROJECT_NAME, STEPS, LangSmithTracer, make_tracer
from scripts import run_notion_freshness as script


class Receiver:
    """Transport substitute retaining only sanitized run payloads."""
    def __init__(self, *, broken=False, **options):
        self.options = options
        self.closed = False
        self.created = False
        self.runs = []
        self.broken = broken
        self.send_attempts = 0

    def create_run(self, **payload):
        self.send_attempts += 1
        if self.broken:
            raise RuntimeError('SYNTHETIC TRANSPORT SECRET')
        self.runs.append(payload)

    def close(self):
        self.closed = True

    def factory(self, **options):
        self.created = True
        self.options = options
        return self


def _text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding='utf-8', newline='\n')


def synthetic_inputs(root: Path) -> tuple[Path, Path]:
    mock, knowledge = root / 'data' / 'mock', root / 'knowledge'
    for name, value in {'cases.json': '[]', 'events.jsonl': '', 'distractors.jsonl': '',
                        'checklist.jsonl': ''}.items():
        _text(mock / name, value)
    template = KnowledgeDoc(observed_at='2000-01-01T00:00:00+09:00',
        observed_precision='second', observed_basis='declared synthetic replay assumption', observed_kind='replay_assumption', id='onboarding-checklist', kind='template', version='v1',
        effective_from=date(2026, 11, 18), title='Synthetic template', source='synthetic',
        item_ids=('ON-01',), access_scope='llm_allowed',
        body='## Synthetic section\n| ID | 항목 | 담당 |\n| --- | --- | --- |\n| ON-01 | Setup | HR |\n',
        path=Path('template.md'))
    policy = template.model_copy(update={'id': 'sample-policy', 'kind': 'policy',
        'version': 'p1', 'item_ids': (), 'body': 'Synthetic policy.\n'})
    for index, doc in enumerate((template, policy)):
        metadata = doc.model_dump(mode='json', exclude={'body', 'path'})
        _text(knowledge / f'doc-{index}.md', '---\n' + yaml.safe_dump(metadata,
              allow_unicode=True) + '---\n' + doc.body)
    system, user = build_draft_context(policy, template, as_of=date(2026, 11, 18), allow_replay=True)
    key = text_hash(json.dumps([DRAFT_MODEL, PROMPT_VERSION, system, user], ensure_ascii=False))
    response = {'drafts': [{'item_id': 'ON-01', 'section': None, 'op': 'modify',
        'proposed': 'Synthetic safer setup', 'quote': 'Synthetic policy.',
        'check': {'method': 'field_contains', 'item_id': 'ON-01',
                  'fields': {'항목': 'Synthetic safer setup'}, 'expect_present': None,
                  'keywords': [], 'version': None, 'text': None}}]}
    _text(mock / 'llm_cache' / f'{key}.json', json.dumps({'model': DRAFT_MODEL,
          'prompt_version': PROMPT_VERSION, 'response': json.dumps(response, ensure_ascii=False)},
          ensure_ascii=False))
    build_synthetic_snapshots(knowledge, root / 'snapshots',
                              [datetime(2026, 11, 18, 18, tzinfo=KST)], allow_replay=True)
    return mock, root / 'snapshots'


def _seed_runs(runs: Path) -> None:
    """A valid earlier successful output must survive every comparison run."""
    at = datetime(2026, 11, 17, 18, tzinfo=KST)
    previous = FreshnessFile(schema_version='1.0', as_of=at, runner='pipeline',
        rules_version='synthetic', knowledge_version='synthetic v1', signals=[], proposals=[],
        summary=FreshnessSummary(signals=0, judgement={'확정': 0, '확인 필요': 0},
            reflection={'반영됨': 0, '남음': 0, '확인 필요': 0, '반영하지 않음': 0},
            retro={'반영됨': 0, '남음': 0, '확인 필요': 0}))
    write_json(previous, freshness_path(at.date(), runs / '20261117T180000'))
    write_policy_state(runs / '20261117T180000', default_access_policy())


def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in sorted(root.rglob('*')) if p.is_file()}


def _payload_check(runs: list[dict]) -> bool:
    for run in runs:
        if set(run) != {'id', 'name', 'run_type', 'inputs', 'outputs', 'parent_run_id',
                        'trace_id', 'project_name', 'start_time', 'end_time', 'dotted_order', 'error'}:
            return False
        if run['inputs'] or run['name'] not in STEPS or run['project_name'] != PROJECT_NAME:
            return False
        allowed = {'calls', 'completion_attempts', 'anthropic_requests', 'elapsed_ms', 'error_code'}
        if run['name'] == 'run':
            outputs = run['outputs']
            usage = {'input_tokens', 'output_tokens', 'usage_status'}
            if not usage <= outputs.keys():
                return False
            if any(value is not None and (type(value) is not int or value < 0)
                   for value in (outputs['input_tokens'], outputs['output_tokens'])):
                return False
            status = outputs['usage_status']
            if type(status) is not str or status not in ('no_provider_requests', 'reported', 'partial',
                                                         'not_reported', 'invalid'):
                return False
            allowed |= usage
        if set(run['outputs']) - allowed:
            return False
        for name in ('calls', 'completion_attempts', 'anthropic_requests'):
            if type(run['outputs'].get(name)) is not int or run['outputs'][name] < 0:
                return False
        if run['outputs']['calls'] != run['outputs']['completion_attempts']:
            return False
    return not any(secret in json.dumps(runs, default=str) for secret in
                   ('Synthetic policy', 'Synthetic safer setup', 'synthetic-key',
                    'SYNTHETIC TRANSPORT SECRET'))


def _invoke_mode(mock: Path, snapshots: Path, runs: Path, case: str, mode: str,
                 receiver: Receiver) -> tuple:
    environment = {} if mode == 'no_key' else {'LANGSMITH_API_KEY': 'synthetic-key'}
    stdout, stderr = StringIO(), StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        code = script.main(['--mock', str(mock), '--snapshots', str(snapshots),
            '--runs', str(runs), '--drafter', 'cached' if case == 'success' else 'none',
            '--trace', 'none' if mode == 'off' else 'langsmith'],
            client_factory=receiver.factory, tracing_env=environment)
    return _files(runs), stdout.getvalue(), stderr.getvalue(), code


def _received_tree_valid(receiver: Receiver, case: str, mode: str) -> bool:
    if mode in ('off', 'no_key'):
        return not receiver.created and not receiver.runs and receiver.send_attempts == 0
    if not receiver.created or not receiver.closed:
        return False
    if mode == 'send_failure':
        return not receiver.runs and receiver.send_attempts == 1
    if len(receiver.runs) != 2:
        return False
    by_name = {run['name']: run for run in receiver.runs}
    if set(by_name) != {'run', 'freshness'}:
        return False
    root, child = by_name['run'], by_name['freshness']
    if (root['parent_run_id'] is not None or root['trace_id'] != root['id']
            or root['id'] == child['id'] or child['parent_run_id'] != root['id']
            or child['trace_id'] != root['id']):
        return False
    if (not child['dotted_order'].startswith(root['dotted_order'] + '.')
            or not root['start_time'] <= child['start_time'] <= child['end_time'] <= root['end_time']):
        return False
    for run in receiver.runs:
        expected_error = None if case == 'success' else 'draft_incomplete'
        if (run['outputs']['completion_attempts'] != (1 if case == 'success' else 0)
                or run['outputs']['anthropic_requests'] != 0
                or run['error'] != expected_error
                or run['outputs'].get('error_code') != expected_error):
            return False
    return True


def _mode_valid(current: tuple, preserved: dict, receiver: Receiver,
                case: str, mode: str) -> bool:
    files, stdout, stderr, code = current
    if code != (0 if case == 'success' else 1) or not _payload_check(receiver.runs):
        return False
    if case == 'success' and stderr:
        return False
    if case == 'draft_incomplete' and not stderr.endswith('sample-policy: draft_incomplete\n'):
        return False
    if not _received_tree_valid(receiver, case, mode):
        return False
    return all(files.get(name) == data for name, data in preserved.items())


def _mode_report(mode: str, current: tuple, equal: bool, receiver: Receiver, valid: bool) -> dict:
    files, stdout, stderr, code = current
    return {'mode': mode, 'equal': equal, 'exit_code': code,
            'files': {name: text_hash(data.decode('utf-8')) for name, data in files.items()},
            'stdout': text_hash(stdout), 'stderr': text_hash(stderr),
            'client_created': receiver.created,
            'trace_valid': valid, 'received_runs': len(receiver.runs),
            'trace_outputs': [{'step': run['name'], **run['outputs']} for run in receiver.runs]}


def _compare_case(root: Path, mock: Path, snapshots: Path, case: str,
                  inputs_before: dict) -> tuple[dict, int, bool]:
    runs, reference, modes, payloads, valid = root / 'runs', None, [], 0, True
    for mode in ('off', 'on', 'send_failure', 'no_key'):
        if runs.exists():
            shutil.rmtree(runs)
        _seed_runs(runs)
        preserved = _files(runs)
        receiver = Receiver(broken=mode == 'send_failure')
        current = _invoke_mode(mock, snapshots, runs, case, mode, receiver)
        if reference is None:
            reference = current
        equal = current == reference
        mode_valid = _mode_valid(current, preserved, receiver, case, mode)
        valid &= (equal and mode_valid
                  and _files(root / 'inputs') == inputs_before)
        payloads += len(receiver.runs)
        modes.append(_mode_report(mode, current, equal, receiver, mode_valid))
        shutil.copytree(runs, root / case / mode)
    return {'case': case, 'modes': modes}, payloads, valid


def compare_trace(root: Path, *, loopback: bool = True) -> dict:
    root = output_path(root)
    root.mkdir(parents=True, exist_ok=True)
    mock, snapshots = synthetic_inputs(root / 'inputs')
    report = {'status': 'equal', 'network_calls': 0, 'payloads': 0, 'cases': [],
              'real_langsmith': 'not_run', 'page_rendering': 'not_run',
              'transport_scope': 'synthetic_receiver_and_optional_localhost',
              'counter_semantics': {'calls': 'legacy_alias_of_completion_attempts',
                  'completion_attempts': 'complete_calls_outside_cache_including_failures',
                  'anthropic_requests': 'sdk_messages_create_attempts_including_failures'}}
    inputs_before = _files(root / 'inputs')
    report['inputs'] = {name: text_hash(data.decode('utf-8')) for name, data in inputs_before.items()}
    for case in ('success', 'draft_incomplete'):
        result, count, valid = _compare_case(root, mock, snapshots, case, inputs_before)
        report['cases'].append(result)
        report['payloads'] += count
        if not valid:
            report['status'] = 'different'
    if loopback:
        report['loopback'] = loopback_check()
        if report['loopback']['status'] != 'send_failed':
            report['status'] = 'different'
    return report


def loopback_check() -> dict:
    """Actual installed Client, connection refusal only; never a hosted request."""
    from recon.tracing import _client_factory
    constructed = []
    def factory(**options):
        options.update(api_urls={'http://127.0.0.1:9': 'synthetic-key'}, timeout_ms=100)
        client = _client_factory(**options)
        constructed.append(True)
        return client
    tracer = make_tracer('langsmith', client_factory=factory,
                         environ={'LANGSMITH_API_KEY': 'synthetic-key'})
    with tracer.span('freshness'):
        tracer.count_call()
    tracer.close()
    failed = constructed and isinstance(tracer, LangSmithTracer) and tracer.send_failed
    return {'status': 'send_failed' if failed else 'unexpected_success',
            'external_network_calls': 0, 'scope': 'localhost_only', 'hosted_langsmith': 'not_run'}


def main(args) -> int:
    if args.live:
        print('equivalence: invalid_trace_mode')
        return 2
    try:
        destination = output_path(args.out or Path(__file__).resolve().parents[1] / 'out/e825/trace')
        destination.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix='execution-', dir=destination))
        report = compare_trace(work)
        _atomic_text(destination / 'report.json', json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        _atomic_text(destination / 'report.md', '# E8-25 관측 비교\n\n```json\n' +
                     json.dumps(report, ensure_ascii=False, indent=2) + '\n```\n')
    except FailClosedError as error:
        import sys
        print(error.code, file=sys.stderr)
        return 2
    except Exception:
        print('equivalence: trace_comparison_failed')
        return 2
    print(f"equivalence: {report['status']}")
    return 0 if report['status'] == 'equal' else 1
