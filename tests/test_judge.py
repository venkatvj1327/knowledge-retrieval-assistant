"""LLM-judge plumbing with a fake client (no network, no key)."""
from eval.judge import judge_row, parse_judge_reply, _claims


class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def complete(self, model, system, user, max_tokens, temperature):
        self.calls.append({"model": model, "system": system, "user": user,
                           "max_tokens": max_tokens, "temperature": temperature})
        assert "Sources:" in user
        return self.reply


def test_parse_reply_extracts_claims_json():
    reply = 'Here you go: {"claims": [{"claim": "a", "supported": true}, {"claim": "b", "supported": false}]}'
    claims = parse_judge_reply(reply)
    assert [c["supported"] for c in claims] == [True, False]


def test_judge_row_counts_supported_claims():
    row = {"id": "G001", "answer": "Hold 15 seconds. [S1] Uncited claim.", "citations": [
        {"sid": "S1", "chunk_id": "nethub-r7-revB#3"}]}
    chunks = {"nethub-r7-revB#3": "NetHub R7 > Reset\nHold the reset button for 15 seconds."}
    client = FakeClient('{"claims": [{"claim": "Hold 15 seconds.", "supported": true}]}')
    out = judge_row(client, "anthropic/claude-sonnet-5.5", row, chunks)
    assert out["claims"] == 1 and out["supported"] == 1
    assert client.calls[0]["model"] == "anthropic/claude-sonnet-5.5"
    assert client.calls[0]["temperature"] == 0.0


def test_claims_skip_notes_and_refusals():
    text = "Hold 15 seconds. [S1]\nNote: sources disagree on 'factory reset'. I don't know based on the available documentation."
    assert _claims(text) == ["Hold 15 seconds. [S1]"]
