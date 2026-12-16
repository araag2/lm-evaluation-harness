import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_augexp_fresh as bf


def r(sid, mode, rid=None):
    return {"id": rid or f"{sid}-{mode}", "source_id": sid, "Statement": "s", "augmentation": {"mode": mode}}


def test_fresh_rows_drop_pilot_statements_and_add_only_their_extra_variants():
    base = [r("p1", "original"), r("p1", "recast"), r("f1", "original"), r("f1", "append_definition")]
    extra = [r("f1", "contrary"), r("f1", "original", "f1-orig-copy"), r("p1", "numeric"), r("x9", "numeric")]
    rows = bf.fresh_rows(base, extra, {"p1"}, ["id", "source_id", "Statement"])
    assert [row["id"] for row in rows] == ["f1-original", "f1-append_definition", "f1-contrary"]
    assert rows[2]["augmentation"] == {"mode": "contrary", "effect": "original"}
