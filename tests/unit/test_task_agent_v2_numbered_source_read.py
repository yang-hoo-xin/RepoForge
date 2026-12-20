"""Model wire display, raw edit evidence and byte accounting for one source window."""

import json

from src.libs.llm.agent_turn import OllamaChatAgentAdapter
from tests.unit.test_task_agent_v2_line_endings import prepared_session


def test_numbered_source_reaches_native_next_turn_and_preserves_raw_evidence(tmp_path):
    source = "first\r\n\r\n13:literal\r\nlast"
    session, _, _ = prepared_session(tmp_path, source, legacy_exact=False)
    payloads = []

    def send(url, payload, headers):
        payloads.append(payload)
        if len(payloads) == 1:
            message = {"role": "assistant", "content": "", "tool_calls": [{"function": {
                "name": "source_read", "arguments": {"path": "A.cs", "start_line": 2, "line_count": 3}}}]}
            reason = "stop"
        else:
            message = {"content": ""}
            reason = "length"
        return {"model": "local", "done": True, "message": message, "done_reason": reason,
                "prompt_eval_count": 100, "eval_count": 20}

    adapter = OllamaChatAgentAdapter(base_url="http://127.0.0.1:11434", model="local",
                                     max_output_tokens=4096, context_window=65536, request_sender=send)
    result = session.run(adapter, session.observe_dispatch_event)
    assert len(payloads) == 2, result.termination
    wire = next(m for m in payloads[1]["messages"] if m["role"] == "tool")
    delivered = json.loads(wire["content"])
    assert delivered["value"]["text"] == "2:\r\n3:13:literal\r\n4:last"
    receipt, = session.owner.output_root.glob("tool-receipt-*.json")
    stored = json.loads(receipt.read_bytes())
    raw = stored["output"]
    assert raw["text"] == "\r\n13:literal\r\nlast"
    assert session.state.load(raw["source_view_ref"])["text"] == source
    envelope = {"name": "source_read", "call_id": stored["origin"]["call_id"], "output": delivered}
    charged = len(json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode())
    assert result.observation_bytes == charged
