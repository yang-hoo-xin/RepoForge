import hashlib
import json

from scripts.measure_maintainer_attempt import solver_costs


def test_timed_out_request_does_not_turn_responded_tokens_into_total_usage(tmp_path):
    def save(name, body):
        raw = json.dumps(body).encode()
        path = tmp_path / name
        path.write_bytes(raw)
        return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}

    def turn(number):
        wire = save(f"wire-{number}.json", {"messages": ["test"]})
        request = save(f"request-{number}.json", {"turn": number})
        reservation = str(number)
        dispatch = save(f"dispatch-{number}.json", {"reservation_id": reservation, "request_ref":request, "turn": number})
        return {"turn":number, "reservation_id":reservation, "dispatch_ref":dispatch, "request_ref":request,
                "provider_request_ref":wire, "provider_request_sha256":wire["sha256"],
                "provider_request_capture_boundary":"loopback_httpx_request_event"}

    completed = {**turn(1), "status":"responded", "usage_available":True, "response_ref":save("response.json", {
        "tool_calls":[], "usage":{"input_tokens":50, "output_tokens":6}})}
    timed_out = {**turn(2), "status":"failed"}
    measurement = solver_costs({"provider_turns":[completed, timed_out], "completed_tool_records":[]}, tmp_path)
    assert measurement["solver_transport_attempts_verified"] == 2
    assert measurement["solver_responses_observed"] == 1
    assert measurement["solver_usage"]["input_tokens"] is None
    assert measurement["responded_usage_known_subtotal"]["input_tokens"] == 50
