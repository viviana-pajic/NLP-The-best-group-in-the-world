"""Reproduce the same task cases with independently selected router and answerer."""
import argparse
import asyncio
import hashlib
import ipaddress
import platform
import re
import subprocess
import sys
from os import getenv
from pathlib import Path
from statistics import median
from uuid import uuid4
import httpx

from agent.graph import DEFAULT_MCP_URL, build_graph
from agent.model_config import LIGHT_ROUTER, ModelSpec, build_model_options
from agent.telemetry import run_turn
from .agent_cases import checks
from .reporting import ROOT, read_json, write_csv, write_json

BASE = "groq:openai/gpt-oss-20b"
LIGHT = "groq:" + LIGHT_ROUTER
PRESETS = {"baseline": (BASE, BASE), "specialized": (LIGHT, BASE),
           "alternate": (LIGHT, "groq:qwen/qwen3.8-27b"),
           "local": ("ollama:qwen3.5:2b", "ollama:qwen3.5:2b")}
SMALL = {"vivi-02", "vivi-03", "vivi-06", "tommy-01", "muneeb-04", "muneeb-06"}
FACTS = {
    "vivi-02": (r"\b3\s*(?:to|[–-])\s*4\s*(?:minutes?|min)\b", r"\blow heat\b"),
    "vivi-03": (r"\b(?:not|isn't|no)\b", r"\bsmoked beef\b"),
    "muneeb-04": (r"\b1\s*g\b", r"\bground cumin\b", r"\btoast\w*\b", r"\bgrind\w*\b"),
    "unseen-allergen": (r"\bmilk\b", r"\bcross-contact\b"),
}
UNSEEN = [
    {"id": "unseen-allergen", "history": [], "user_input": "Which allergens are listed for Sweet Lassi?",
     "expected_route": "retrieval", "expected_recipe_ids": ["sweet_lassi"]},
    {"id": "unseen-pantry", "history": [],
     "user_input": "What can I cook in 15 minutes with tomatoes, cucumber, onion and lemon?",
     "expected_route": "mcp_tool", "expected_recipe_ids": []},
]


def hardware():
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        gpu = None
    try:
        import psutil
        ram = round(psutil.virtual_memory().total / 1024**3, 2)
    except ImportError:
        ram = None
    return {"os": platform.platform(), "python": platform.python_version(),
            "processor": platform.processor(), "system_ram_gib": ram, "nvidia_gpu_name_vram_mib_driver": gpu}


def loopback_socket_guard(event, arguments):
    """Block outbound Python sockets and DNS lookups during an offline CLI run."""
    if event not in {"socket.connect", "socket.getaddrinfo"}:
        return
    address = arguments[1] if event == "socket.connect" else arguments[0]
    if isinstance(address, tuple):
        address = address[0]
    if address in ("localhost", None):
        return
    try:
        allowed = ipaddress.ip_address(address).is_loopback
    except (ValueError, TypeError):
        allowed = False
    if not allowed:
        raise PermissionError("Blocked a non-loopback socket or DNS lookup in the local benchmark.")


def score(case, turn):
    observed = checks(case, turn)
    if expected := FACTS.get(case["id"]):
        observed["reference_fragments_present"] = all(re.search(p, turn["answer"], re.I) for p in expected)
    if case["id"] == "unseen-pantry":
        recipes = (turn.get("tool_result") or {}).get("recipes", [])
        observed["pantry_results_within_limit"] = bool(recipes) and all(r["cooking_time_min"] <= 15 for r in recipes)
    return observed


async def run(args):
    cases = read_json(ROOT / "data/eval_cases.json")
    if not args.full:
        cases = [case for case in cases if case["id"] in SMALL]
    cases += UNSEEN
    if args.case_id:
        cases = [case for case in cases if case["id"] in args.case_id]
        if {case["id"] for case in cases} != set(args.case_id):
            raise ValueError("Unknown or excluded case ID.")
    digest = hashlib.sha256()
    for path in sorted((ROOT / "data").rglob("*.json")):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes())
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    existing = directory / "config.json"
    if existing.exists():
        raise ValueError("Choose a fresh output directory to preserve previous runs.")
    write_json(existing, {"corpus_sha256": digest.hexdigest(), "hardware": hardware(), "cases": cases,
                           "strategy": "section", "rerank": False, "presets": args.preset, "repeats": args.repeats,
                           "overrides": {"router": args.router, "answerer": args.answerer},
                           "local_settings": {name: getenv("FLAVOR_OLLAMA_" + name) for name in
                                              ("CONTEXT", "MAX_TOKENS", "KEEP_ALIVE", "TEMPERATURE")}})
    rows = []
    summary = []
    for label in args.preset:
        base_router, base_answerer = PRESETS[label]
        specs = [ModelSpec.parse(text) for text in (args.router or base_router, args.answerer or base_answerer)]
        local_backend = None
        if any(spec.provider == "ollama" for spec in specs):
            from agent.ollama_backend import OllamaBackend
            local_backend = OllamaBackend()
            try:
                write_json(directory / f"{label}_ollama_before.json", await local_backend.runtime_info())
            except (httpx.HTTPError, ValueError) as exc:
                write_json(directory / f"{label}_unavailable.json", {"stage": "Ollama preflight",
                                                                     "error": type(exc).__name__})
                print(f"{label}: Ollama unavailable ({type(exc).__name__}).")
                continue
        graph = build_graph(args.mcp_url, **build_model_options(*specs))
        current = []
        limited = False
        for repeat in range(args.repeats):
            for case in cases:
                config = {"configurable": {"thread_id": uuid4().hex}}
                turns = [await run_turn(graph, question, config) for question in [*case["history"], case["user_input"]]]
                outcome = score(case, turns[-1])
                fields = {"preset": label, "router": str(specs[0]), "answerer": str(specs[1]),
                          "id": case["id"], "repeat": repeat + 1, **outcome, "passed_checks": all(outcome.values())}
                row = {**fields, "generation_outcome": turns[-1].get("generation_outcome"),
                       "latency_ms": turns[-1]["telemetry"]["latency_ms"], "turns": turns}
                rows.append(row)
                current.append(row)
                write_json(directory / "turns.json", rows)
                if any((t.get("model_error") or {}).get("status") == 429 for t in turns):
                    limited = True
                    break
            if limited:
                break
        calls = [call for row in current for turn in row["turns"] for call in turn["model_calls"]]
        latencies = [c["first_content_ms"] for c in calls if c.get("first_content_ms") is not None]
        summary.append({"preset": label, "attempted": len(current), "planned": len(cases) * args.repeats,
                        "route_matches": sum(r["route_correct"] for r in current),
                        "passed_checks": sum(r["passed_checks"] for r in current), "model_calls": len(calls),
                        "failed_model_calls": sum(bool(c.get("error")) for c in calls),
                        "validated_answers": sum(r["generation_outcome"] == "validated and cited" for r in current),
                        "fallback_answers": sum(r["generation_outcome"] == "saved substitution fallback" for r in current),
                        "median_final_turn_ms": median(r["latency_ms"] for r in current),
                        "first_content_observations": len(latencies),
                        "median_first_content_ms": median(latencies) if latencies else None,
                        "rate_limited": limited})
        write_csv(directory / "summary.csv", summary)
        if local_backend:
            try:
                write_json(directory / f"{label}_ollama_after.json", await local_backend.runtime_info())
            except (httpx.HTTPError, ValueError):
                print(f"{label}: final Ollama runtime metadata unavailable.")
        if limited:
            break
    columns = ("preset", "router", "answerer", "id", "repeat", "route_correct", "selected_recipe_correct",
               "numeric_correct", "remembered_batch", "reference_fragments_present", "pantry_results_within_limit",
               "passed_checks", "generation_outcome", "latency_ms")
    write_csv(directory / "cases.csv", [{key: row.get(key) for key in columns} for row in rows])
    call_columns = ("provider", "model", "stage", "mode", "prompt_tokens", "completion_tokens", "first_content_ms",
                    "latency_ms", "load_ms", "tokens_per_second", "error", "fallback")
    write_csv(directory / "model_calls.csv", [
        {"preset": row["preset"], "id": row["id"], "repeat": row["repeat"], "turn": i,
         **{key: call.get(key) for key in call_columns}}
        for row in rows for i, turn in enumerate(row["turns"], 1) for call in turn["model_calls"]
    ])
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, action="append", required=True)
    parser.add_argument("--router", help="Override with groq:<model> or ollama:<model>.")
    parser.add_argument("--answerer", help="Override with groq:<model> or ollama:<model>.")
    parser.add_argument("--full", action="store_true", help="Include all 18 frozen scenarios plus unseen cases.")
    parser.add_argument("--case-id", action="append", help="Retain identified cases from the selected set.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--mcp-url", default=getenv("FLAVOR_MCP_URL", DEFAULT_MCP_URL))
    parser.add_argument("--loopback-only", action="store_true", help="Block Python network egress except loopback.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    if args.loopback_only:
        sys.addaudithook(loopback_socket_guard)
    asyncio.run(run(args))
