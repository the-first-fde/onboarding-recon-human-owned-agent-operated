"""Extensible checklist identifiers and the datapack evaluation boundary."""
import re

import pytest
from pydantic import BaseModel, Field, ValidationError

from recon.item_ids import ITEM_ID_PATTERN, ITEM_ID_EXTRACT, is_item_id, item_id_sort_key


class Item(BaseModel):
    item_id: str = Field(pattern=ITEM_ID_PATTERN)


@pytest.mark.parametrize("value", ["ON-00", "ON-001", "ON-057", "ON-10000", "ON-1", "on-01", "ON-01 ", "ON-01\n", "ON-５７", "ON-٥٧"])
def test_invalid_ids(value):
    assert not is_item_id(value)
    with pytest.raises(ValidationError):
        Item(item_id=value)


@pytest.mark.parametrize("value", ["ON-01", "ON-57", "ON-100", "ON-9999"])
def test_valid_ids(value):
    assert is_item_id(value)
    assert Item(item_id=value).item_id == value


def test_extraction_and_numeric_order():
    assert ITEM_ID_EXTRACT.findall("ON-100 ON-57 ON-10000 XON-01 ON-01") == ["ON-100", "ON-57", "ON-01"]
    assert sorted(["ON-100", "ON-57"], key=item_id_sort_key) == ["ON-57", "ON-100"]


def test_schema_pattern_matches_contract():
    assert Item.model_json_schema()["properties"]["item_id"]["pattern"] == ITEM_ID_PATTERN


def test_synthetic_end_to_end(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import yaml
    from recon.api import create_app
    from recon.api_engine import ApiEngine
    from recon.knowledge import load_knowledge, active_items
    from recon.pipeline import run
    from recon.retriever import RetrievalQuery, retrieve
    from recon.output import StatusFile, KnowledgeRef, make_proposal_id
    from test_pipeline import SyntheticCollector, make_case, make_rule, make_rules, stamp
    from collection_helpers import synthetic_cutoff

    meta = dict(id="onboarding-checklist", kind="template", title="Synthetic",
                source="synthetic", version="v3.1", effective_from="2026-01-01",
                effective_to=None, item_ids=["ON-57", "ON-100"], access_scope="llm_allowed",
                observed_at="2000-01-01T00:00:00+09:00", observed_basis="manifest",
                observed_precision="second", observed_kind="observed")
    (tmp_path / "synthetic.md").write_text(
        "---\n" + yaml.safe_dump(meta) + "---\n| ON-57 | first |\n| ON-100 | second |\n",
        encoding="utf-8", newline="\n")
    kb = load_knowledge(tmp_path)
    case = make_case()
    day = stamp().date()
    assert set(active_items(kb, case, day)) == {"ON-57", "ON-100"}
    rules_path = tmp_path / "synthetic_rules.yaml"
    rules_path.write_text(yaml.safe_dump(make_rules(make_rule("ON-100"), make_rule("ON-57"))),
                          encoding="utf-8", newline="\n")
    rules = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    status = run(SyntheticCollector(cases=[case]), rules, stamp(), knowledge=kb)
    assert [i.item_id for i in status.cases[0].items] == ["ON-57", "ON-100"]
    assert StatusFile.model_validate_json(status.model_dump_json()) == status
    result = retrieve(kb, RetrievalQuery(item_ids=("ON-100", "ON-57")), as_of=day,
                      observed_as_of=synthetic_cutoff(day))
    assert result[0].matched_item_ids == ("ON-57", "ON-100")
    source = KnowledgeRef(doc_id="synthetic", version="v1", effective_from="2026-01-01", effective_to=None)
    assert make_proposal_id("target", source, "ON-100", "modify") == "target@synthetic@v1/ON-100/modify"
    assert make_proposal_id("target", source, "ON-01", "modify") == "target@synthetic@v1/ON-01/modify"
    engine = ApiEngine(root=tmp_path, data_root=tmp_path / "data")
    monkeypatch.setattr(engine, "status", lambda *args: status)
    client = TestClient(create_app(engine), base_url="http://127.0.0.1")
    response = client.get("/api/status?date=2026-09-03")
    assert response.status_code == 200
    assert StatusFile.model_validate(response.json()) == status


def test_auto_denominator_excludes_extra_rules(tmp_path):
    from eval.score import auto_items
    path = tmp_path / "rules.yaml"
    path.write_text("items:\n  - {id: ON-01, tier: auto}\n  - {id: ON-57, tier: auto}\n  - {id: ON-100, tier: auto}\n", encoding="utf-8", newline="\n")
    assert auto_items(path) == ("ON-01",)


def test_exported_schemas_use_shared_pattern():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "schemas"
    expected = {
        "status.schema.json": [("ItemStatus", "item_id")],
        "bundle.schema.json": [("ItemStatus", "item_id")],
        "freshness.schema.json": [("Target", "item_id"), ("RetroTarget", "item_id"),
                                  ("Reflection", "new_item_id"), ("ReflectionCheck", "item_id")],
    }
    for filename, fields in expected.items():
        schema = json.loads((root / filename).read_text(encoding="utf-8"))
        for model, field in fields:
            prop = schema["$defs"][model]["properties"][field]
            pattern = prop.get("pattern") or prop["anyOf"][0]["pattern"]
            assert pattern == ITEM_ID_PATTERN
