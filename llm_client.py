import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05


def call_llm(messages: list[dict], temperature: float = 0.0, max_tokens: int = 300) -> str:
    """Send chat messages to mock_llm (or live OpenRouter endpoint when LLM_MODE=live) with 429 exponential backoff."""
    mode = os.getenv("LLM_MODE", "mock").strip().lower()
    if mode == "live":
        url = os.getenv("LLM_API_URL", "https://openrouter.ai/api/v1/chat/completions")
        api_key = os.getenv("OPENROUTER_API_KEY", "")
        post_fn = requests.post
    else:
        url = mock_llm.URL
        api_key = os.getenv("OPENROUTER_API_KEY", "offline-mock-key")
        post_fn = mock_llm.post

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for retry in range(4):  # initial attempt + up to 3 retries on 429 only
        resp = post_fn(url, headers=headers, json=payload)
        if resp.status_code == 200:
            data = resp.json()
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                print("[Note] Response truncated: finish_reason='length'")
            return choice["message"]["content"]

        if resp.status_code == 429:
            if retry < 3:
                time.sleep(BASE_DELAY * (2 ** retry))
                continue
            raise RuntimeError("HTTP 429: Rate limit exceeded after 3 retries.")

        if resp.status_code in (400, 401, 404):
            err_msg = resp.json().get("error", {}).get("message", "Request failed")
            raise RuntimeError(f"HTTP {resp.status_code}: {err_msg}")

        raise RuntimeError(f"HTTP {resp.status_code}: Unexpected API error")

    raise RuntimeError("Unreachable retry state")


def run_demos():
    """Runs the four required Task 1 demonstrations against mock_llm."""
    print("=== PART D TASK 1: CLIENT DEMONSTRATIONS ===")

    # (a) Missing Authorization -> 401, Wrong URL -> 404
    mock_llm.reset()
    r401 = mock_llm.post(mock_llm.URL, headers={}, json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]})
    r404 = mock_llm.post("https://openrouter.ai/api/v1/wrong", headers={"Authorization": "Bearer test"}, json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]})
    print(f"(a) No auth status={r401.status_code}, Wrong URL status={r404.status_code}")

    # (b) max_tokens=3 -> finish_reason == "length"
    mock_llm.reset()
    out_short = call_llm([{"role": "user", "content": "Tell me about Tata Play plans."}], max_tokens=3)
    print(f"(b) Short output with max_tokens=3: '{out_short}'")

    # (c) Stateless memory check
    mock_llm.reset()
    no_mem = call_llm([{"role": "user", "content": "What is my name?"}])
    with_mem = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha!"},
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"(c) Without history: '{no_mem}' | With history: '{with_mem}'")

    # (d) 30 calls -> triggers 3 rate limits (429), 33 total post() calls
    mock_llm.reset()
    for i in range(30):
        call_llm([{"role": "user", "content": f"Ping {i}"}])
    print(f"(d) Completed 30 logical calls; total mock_llm.post calls={mock_llm._state['calls']} (3 rate limits recovered)")


if __name__ == "__main__":
    run_demos()