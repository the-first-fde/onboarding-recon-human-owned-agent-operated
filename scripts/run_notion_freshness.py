"""E8-21: 수집된 Notion 스냅샷으로 최신화 결과를 만든다."""
from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Mapping, Sequence
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

from recon.access import KnowledgePolicyError
from recon.collectors import MockCollector
from recon.drafter import AnthropicDraftClient, CachedClient, Drafter
from recon.notion_live import LiveRunError, run_live
from recon.reflection import DEFAULT_DECISIONS
from recon.tracing import CountingClient, NullTracer, make_tracer, record_trace


_LOG = logging.getLogger(__name__)


def main(argv: Sequence[str] | None = None, *, client_factory: Callable | None = None,
         tracing_env: Mapping[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Notion 관측 → 자료 최신화 결과')
    parser.add_argument('--snapshots', type=Path, default=ROOT / 'out/notion/snapshots')
    parser.add_argument('--runs', type=Path, default=ROOT / 'out/notion/runs')
    parser.add_argument('--mock', type=Path, required=True)
    parser.add_argument('--decisions', type=Path)
    parser.add_argument('--drafter', choices=('none', 'cached', 'anthropic'), default='cached')
    parser.add_argument('--trace', choices=('none', 'langsmith'), default='none')
    args = parser.parse_args(argv)
    tracer = NullTracer()
    try:
        tracer = make_tracer(args.trace, client_factory=client_factory, environ=tracing_env)
        collector = MockCollector(args.mock)
        rules = yaml.safe_load((ROOT / 'rules/evidence_rules.yaml').read_text(encoding='utf-8'))
        drafter = None
        if args.drafter != 'none':
            inner = (AnthropicDraftClient(request_observer=lambda: record_trace(tracer, tracer.count_api_request),
                                          usage_observer=lambda i, o: record_trace(tracer, tracer.count_usage, i, o))
                     if args.drafter == 'anthropic' else None)
            drafter = Drafter(CountingClient(CachedClient(inner, args.mock / 'llm_cache'), tracer))
        with tracer.span('freshness'):
            try:
                result = run_live(args.snapshots, args.runs, collector, rules, drafter,
                                  args.decisions if args.decisions is not None
                                  else args.mock / DEFAULT_DECISIONS.name,
                                  rules_version=f"evidence_rules v{rules['version']} · template {rules['template']}")
            except KnowledgePolicyError as error:
                record_trace(tracer, tracer.fail, error.code)
                raise
            except LiveRunError as error:
                record_trace(tracer, tracer.fail, error.code)
                raise
            except Exception:
                record_trace(tracer, tracer.fail, 'engine_failed')
                raise
    except KnowledgePolicyError as error:
        record_trace(tracer, tracer.fail, error.code)
        print(error.code, file=sys.stderr)
        return 1
    except LiveRunError as error:
        record_trace(tracer, tracer.fail, error.code)
        print(str(error), file=sys.stderr)
        return 1
    except Exception as error:
        record_trace(tracer, tracer.fail, 'engine_failed')
        _LOG.debug('%s', type(error).__name__)
        print('live_run_failed', file=sys.stderr)
        return 1
    finally:
        tracer.close()
    if result is not None:
        print(f'freshness: {result}')
    else:
        print('freshness: no_result')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
