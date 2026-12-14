import json

from src.trace_diagnostics import DiagnosticTrace, REQUIRED_FIELDS


def test_jsonl_schema_session_and_redaction(tmp_path):
    path = tmp_path / "events.jsonl"
    trace = DiagnosticTrace(path, "12345678-1234-5678-1234-567812345678")
    trace.emit("ice", "candidate", {
        "address": "192.0.2.10", "port": 3478,
        "username": "hidden-user", "credential": "hidden-password",
        "raw_sdp": "v=0\na=ice-pwd:do-not-log",
    })
    trace.close("failed", "RuntimeError")

    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert records
    assert all(REQUIRED_FIELDS <= record.keys() for record in records)
    assert {record["session_id"] for record in records} == {trace.session_id}
    serialized = path.read_text(encoding="utf-8")
    for secret in ("hidden-user", "hidden-password", "do-not-log", "192.0.2.10"):
        assert secret not in serialized
    assert any(record["event"] == "missing_events" for record in records)
    assert records[-2]["event"] == "outcome"
