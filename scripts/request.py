"""Check a private Responses API request. Sending requires explicit opt-in."""

import argparse, json, os, hashlib
from pathlib import Path
from workspace import ROOT, CONFIG


def check(task, stage, wire):
    model, effort, cap = CONFIG[stage]
    assert wire["model"] == model and wire["reasoning"]["effort"] == effort
    assert wire["max_output_tokens"] == cap and wire["store"] is False
    assert wire.get("truncation", "disabled") == "disabled" and wire["input"]
    assert not wire.get("tools")
    protocol = ROOT / "protocol"
    if stage == "generation":
        schema = json.loads((protocol / "EXACT_OUTPUT_SCHEMAS.json").read_text())[task]
        instructions = protocol / f"PROMPT_{task}.txt"
    else:
        schema = json.loads((protocol / f"{task}_REVIEW_SCHEMA.json").read_text())
        instructions = protocol / f"{task}_SYSTEM_PROMPT.txt"
    assert wire["instructions"].strip() == instructions.read_text().strip()
    assert wire["text"]["format"]["schema"] == schema


def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimization.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["generation", "evaluation"])
    p.add_argument("task")
    p.add_argument("request", type=Path)
    p.add_argument("--send-paid-request", action="store_true")
    a = p.parse_args()
    wire = json.loads(a.request.read_text())
    check(a.task, a.stage, wire)
    if not a.send_paid_request:
        print("Validated offline. No request sent.")
        return
    import httpx

    token = os.environ["OPENAI_API_KEY"]
    digest = hashlib.sha256(json.dumps(wire, sort_keys=True).encode()).hexdigest()
    dest = ROOT / "private" / digest
    dest.mkdir(parents=True, exist_ok=False, mode=0o700)
    (dest / "request.json").write_text(json.dumps(wire))
    with httpx.Client(transport=httpx.HTTPTransport(retries=0), timeout=900) as client:
        res = client.post(
            "https://api.openai.com/v1/responses",
            headers={"Authorization": "Bearer " + token},
            json=wire,
        )
        if res.is_success:
            (dest / "response.json").write_bytes(res.content)
        else:
            raise RuntimeError(
                f"HTTP {res.status_code}. Check processing before any further action."
            )


if __name__ == "__main__":
    main()
