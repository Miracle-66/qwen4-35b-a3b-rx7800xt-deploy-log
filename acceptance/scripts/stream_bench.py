#!/usr/bin/env python3
"""Streaming chat benchmark client for llama-server (OpenAI-compatible /v1/chat/completions).

Spec JSON (argv[1]): {"port": 8080, "turns": [{"prompt": "...", "max_tokens": 512}, ...],
                      "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}
Prints one JSON object: per-turn timings measured from the SSE stream:
  first_token_s   = time to first streamed token (reasoning or content)
  first_reason_s  = time to first reasoning_content delta
  first_content_s = time to first *visible* content delta (first answer text)
  end_s           = total turn wall time
  prompt_tokens / completion_tokens from server usage (or fallback counters)
  server_timings  = final 'timings' object if server sends one
"""
import json
import sys
import time
import urllib.request


def chat_stream(port, messages, max_tokens, temperature, top_p, top_k, presence):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": 0.0,
        "presence_penalty": presence,
    }
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.time()
    res = {
        "first_token_s": None, "first_reason_s": None, "first_content_s": None,
        "end_s": None, "visible_chars": 0, "reason_chars": 0, "content_head": "",
    }
    content_parts = []
    timings = None
    usage = None
    with opener.open(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                j = json.loads(payload)
            except Exception:
                continue
            if j.get("timings"):
                timings = j["timings"]
            if j.get("usage"):
                usage = j["usage"]
            choices = j.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            ct = delta.get("content") or ""
            now = time.time() - t0
            if rc:
                if res["first_reason_s"] is None:
                    res["first_reason_s"] = round(now, 3)
                if res["first_token_s"] is None:
                    res["first_token_s"] = round(now, 3)
                res["reason_chars"] += len(rc)
            if ct:
                if res["first_content_s"] is None:
                    res["first_content_s"] = round(now, 3)
                if res["first_token_s"] is None:
                    res["first_token_s"] = round(now, 3)
                content_parts.append(ct)
                res["visible_chars"] += len(ct)
    res["end_s"] = round(time.time() - t0, 3)
    full_content = "".join(content_parts)
    res["content_head"] = full_content[:80].replace("\n", " ")
    res["_assistant_content"] = full_content
    if usage:
        res["prompt_tokens"] = usage.get("prompt_tokens")
        res["completion_tokens"] = usage.get("completion_tokens")
    if timings:
        res["server_timings"] = {
            k: round(v, 2) if isinstance(v, float) else v
            for k, v in timings.items()
            if k in ("cache_n", "prompt_n", "prompt_ms", "prompt_per_second",
                     "predicted_n", "predicted_ms", "predicted_per_second",
                     "draft_n", "draft_n_accepted")
        }
    return res


def main():
    spec = json.load(open(sys.argv[1], "r", encoding="utf-8"))
    port = spec.get("port", 8080)
    temperature = spec.get("temperature", 1.0)
    top_p = spec.get("top_p", 0.95)
    top_k = spec.get("top_k", 20)
    presence = spec.get("presence_penalty", 0.0)
    messages = []
    out_turns = []
    for turn in spec["turns"]:
        messages.append({"role": "user", "content": turn["prompt"]})
        res = chat_stream(port, messages, turn.get("max_tokens", 512), temperature, top_p, top_k, presence)
        full = res.pop("_assistant_content", "") or "好的"
        messages.append({"role": "assistant", "content": full})
        out_turns.append(res)
    payload = json.dumps({"turns": out_turns}, ensure_ascii=False)
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", encoding="utf-8") as f:
            f.write(payload)
    print(payload)


if __name__ == "__main__":
    main()
