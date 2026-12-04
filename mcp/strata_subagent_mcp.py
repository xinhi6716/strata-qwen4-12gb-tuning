#!/usr/bin/env python3
"""Minimal zero-dependency stdio MCP server bridging Codex / Antigravity to local Strata (Qwen4-35B-A3B @ 260K)."""
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = os.environ.get("STRATA_BASE_URL", "http://127.0.0.1:8090").rstrip("/")
MODEL = os.environ.get("STRATA_MODEL", "Qwen4-35B-A3B-UD-IQ4_XS")


def _http_json(method: str, path: str, payload: dict | None = None, timeout: float = 300.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{BASE_URL}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw}


def call_strata(prompt: str, system_prompt: str = "", max_tokens: int | None = None,
                temperature: float = 0.0, enable_thinking: bool = False) -> str:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    # Official Qwen4 thinking recommendation: up to 262144 thinking + 131072 answer (512K ctx)
    eff_max = max_tokens if max_tokens is not None else (131072 if enable_thinking else 4096)
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": eff_max,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    res = _http_json("POST", "/v1/chat/completions", body, timeout=900.0)
    choice = (res.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    timings = res.get("timings") or {}
    usage = res.get("usage") or {}
    meta = (
        f"\n\n[strata_local | think={enable_thinking} in={usage.get('prompt_tokens', '?')} "
        f"out={usage.get('completion_tokens', '?')} "
        f"decode={timings.get('predicted_per_second', 0):.1f} tok/s "
        f"prefill={timings.get('prompt_per_second', 0):.1f} tok/s]"
    )
    if reasoning and not content:
        return reasoning + meta
    return content + meta


TOOLS = [
    {
        "name": "strata_health",
        "description": "Check if the local Strata Qwen4-35B-A3B (260K) server is running and responsive.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "strata_ask",
        "description": "Send a prompt to the local Qwen4-35B-A3B (260K context) sub-model on Strata. Ideal for heavy summarization, log triage, code drafting, or bulk analysis without spending cloud tokens.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "User prompt to send to the local sub-model."},
                "system_prompt": {"type": "string", "description": "Optional concise system prompt."},
                "max_tokens": {"type": "integer", "description": "Max output tokens (default 2048)."},
                "temperature": {"type": "number", "description": "Sampling temperature (default 0.0 for fastest MTP)."},
                "enable_thinking": {"type": "boolean", "description": "Enable reasoning trace (default false)."},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "strata_analyze_files",
        "description": "Read one or more local files directly on disk (up to ~600 KB / ~200K tokens total) and analyze/summarize them with the local Qwen4-35B-A3B (260K) sub-model, returning only the concise result to save parent context.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Absolute file paths to read and feed into Strata.",
                },
                "instruction": {"type": "string", "description": "What to extract, summarize, audit, or analyze."},
                "max_tokens": {"type": "integer", "description": "Max output tokens (default 2048)."},
                "enable_thinking": {"type": "boolean", "description": "Enable reasoning trace (default false)."},
            },
            "required": ["paths", "instruction"],
        },
    },
]


def handle_tool(name: str, args: dict) -> str:
    if name == "strata_health":
        try:
            h = _http_json("GET", "/health", timeout=5.0)
            return json.dumps({"ok": True, "base_url": BASE_URL, "model": MODEL, "health": h}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({
                "ok": False,
                "base_url": BASE_URL,
                "error": str(e),
                "hint": "Start D:\\Strata\\start-tuned-subagent.bat first.",
            }, ensure_ascii=False)

    if name == "strata_ask":
        mt = int(args["max_tokens"]) if args.get("max_tokens") is not None else None
        return call_strata(
            prompt=args["prompt"],
            system_prompt=args.get("system_prompt", ""),
            max_tokens=mt,
            temperature=float(args.get("temperature", 0.0)),
            enable_thinking=bool(args.get("enable_thinking", False)),
        )

    if name == "strata_analyze_files":
        parts = []
        total_chars = 0
        max_chars = 650_000
        for p_str in args.get("paths") or []:
            p = Path(p_str)
            if not p.exists():
                parts.append(f"=== FILE NOT FOUND: {p_str} ===\n")
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            if total_chars + len(txt) > max_chars:
                txt = txt[: max(0, max_chars - total_chars)] + "\n...[truncated]..."
            total_chars += len(txt)
            parts.append(f"=== FILE: {p_str} ===\n{txt}\n")
            if total_chars >= max_chars:
                break
        full_prompt = "".join(parts) + "\n=== INSTRUCTION ===\n" + args["instruction"]
        return call_strata(
            prompt=full_prompt,
            system_prompt="You are a concise, high-precision local analysis sub-model. Follow the instruction strictly and cite exact line numbers, symbols, or values.",
            max_tokens=int(args.get("max_tokens", 2048)),
            temperature=0.0,
            enable_thinking=bool(args.get("enable_thinking", False)),
        )

    raise ValueError(f"Unknown tool: {name}")


def send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        if method == "notifications/initialized":
            continue
        if method == "initialize":
            send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "strata-local", "version": "1.0.0"},
                },
            })
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            try:
                out = handle_tool(params.get("name", ""), params.get("arguments") or {})
                send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": out}], "isError": False},
                })
            except Exception as e:
                send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": f"Error: {e}"}], "isError": True},
                })
        elif req_id is not None:
            send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown method: {method}"}})


if __name__ == "__main__":
    main()
