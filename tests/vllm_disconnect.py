"""Run manually against an idle local deployment to exercise V1 stream aborts."""
import json
from pathlib import Path
import time
from urllib.request import build_opener, ProxyHandler, Request

HOST = "http://127.0.0.1:8000"
client = build_opener(ProxyHandler({}))


def metrics():
    with client.open(HOST + "/metrics", timeout=5) as response:
        rows = response.read().decode().splitlines()
    # AsyncLLM removes cancelled streams from OutputProcessor before final stats.
    # Only the replacement should reach a normal or error completion.
    return {
        key: sum(float(row.split()[-1]) for row in rows if row.startswith("vllm:" + key + "{")
                 and 'finished_reason="abort"' not in row)
        for key in ("request_success_total", "generation_tokens_total", "num_requests_running",
                    "num_requests_waiting", "kv_cache_usage_perc")
    }


def prompt(text, stream):
    key = (Path.home() / ".config/glm-mega/api-key").read_text().strip()
    body = dict(model="glm-5.3-flash", messages=[dict(role="user", content=text)],
                max_tokens=64 if stream else 8, temperature=0, stream=stream)
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    req = Request(HOST + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    return client.open(req, timeout=10)


def main():
    before = metrics()
    assert not before["num_requests_running"] and not before["num_requests_waiting"]
    with prompt("从1开始按顺序写到100，逗号分隔。", True) as response:
        for line in response:
            if line.startswith(b"data: {") and json.loads(line[6:])["choices"][0]["delta"].get("content"):
                break
        else:
            raise AssertionError("no content before disconnect")
    with prompt("只回答一个数字。三加四等于几？", False) as response:
        reply = json.load(response)
        assert reply["choices"][0]["message"]["content"].strip() == "7"
    until = time.monotonic() + 2
    while True:
        after = metrics()
        if not (after["num_requests_running"] or after["num_requests_waiting"]
                or after["kv_cache_usage_perc"]):
            assert after["request_success_total"] == before["request_success_total"] + 1, after
            generated = after["generation_tokens_total"] - before["generation_tokens_total"]
            stream_tokens = generated - reply["usage"]["completion_tokens"]
            assert 0 < stream_tokens < 64, stream_tokens
            print(f"Stream stopped after {stream_tokens:g} reported tokens. "
                  "Replacement answered 7. No busy requests or KV blocks.")
            return
        if time.monotonic() > until:
            raise AssertionError(after)
        time.sleep(0.1)


if __name__ == "__main__":
    main()
