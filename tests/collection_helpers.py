"""Explicit successful reports for synthetic collectors (E10-02 D2)."""
from recon.access import default_access_policy
from recon.snapshot import CollectionReport, SourceOutcome


SYNTHETIC_POLICY = default_access_policy()


class SuccessfulCollection:
    def report(self, as_of):
        policy = getattr(self, 'policy', None) or SYNTHETIC_POLICY
        return CollectionReport(as_of, tuple(SourceOutcome(f'{channel}:{kind}', 'ok', as_of)
                                              for channel, kind in sorted(policy.allowed)))


def synthetic_cutoff(day):
    """The declared 18:00 KST execution time for synthetic date-based tests."""
    from datetime import datetime, time
    from recon.clock import KST
    return day if isinstance(day, datetime) else datetime.combine(day, time(18), KST)


def write_snapshot_fixture_manifest(folder, documents):
    """Declare matching capture metadata when creating a new synthetic snapshot."""
    import json
    from datetime import datetime
    import yaml
    from recon.knowledge import capture_metadata
    for path in folder.glob('*.md'):
        _, header, body = path.read_text(encoding='utf-8').split('---', 2)
        metadata = yaml.safe_load(header)
        identifier = metadata['id']
        if identifier in documents:
            metadata.update(capture_metadata(datetime.fromisoformat(documents[identifier]['observed_at']), 'manifest'))
            path.write_text('---\n'+yaml.safe_dump(metadata,allow_unicode=True)+'---'+body,
                            encoding='utf-8',newline='\n')
    (folder/'manifest.json').write_text(json.dumps({'documents':documents}),encoding='utf-8',newline='\n')
