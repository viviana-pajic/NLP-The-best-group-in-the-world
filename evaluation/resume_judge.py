"""Finish saved Ragas samples under Groq quotas, with identical-input reuse."""
import argparse
import asyncio
from collections import Counter, deque
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
import os
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

from dotenv import dotenv_values
import httpx
from openai import AsyncOpenAI

from .benchmark import judge_metrics, metric_input, settings
from .reporting import METRICS, ROOT, read_json, summarize, write_json


class QuotaTransport(httpx.AsyncHTTPTransport):
    def __init__(self, budget_seconds, tokens_per_minute=8000):
        super().__init__()
        self.deadline = monotonic() + budget_seconds
        self.exhausted = False
        self.limit = None
        self.window = deque()
        self.token_budget = int(tokens_per_minute * 0.94)

    async def pace(self, estimate):
        while True:
            now = monotonic()
            while self.window and now - self.window[0][0] >= 60:
                self.window.popleft()
            if not self.window or sum(tokens for _, tokens in self.window) + estimate <= self.token_budget:
                return
            await asyncio.sleep(max(0, self.window[0][0] + 60 - now) + 0.5)

    @staticmethod
    def retry_after(headers):
        value = headers.get("retry-after")
        if not value:
            return None
        try:
            seconds = float(value)
        except ValueError:
            try:
                seconds = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError):
                return None
        return max(0, seconds) if math.isfinite(seconds) else None

    async def handle_async_request(self, request):
        # Reserve a conservative amount before sending, then account for reported usage.
        estimate = max(1, len(await request.aread()) // 3 + 650)
        labels = {"tokens per day": "daily token quota", "tokens per minute": "tokens per minute",
                  "requests per day": "daily request quota", "requests per minute": "requests per minute"}
        for attempt in range(5):
            await self.pace(estimate)
            started = monotonic()
            response = await super().handle_async_request(request)
            if response.status_code < 300:
                await response.aread()
                try:
                    usage = response.json().get("usage") or {}
                    tokens = int(usage.get("total_tokens", 0))
                except (TypeError, ValueError):
                    tokens = 0
                self.window.append((started, max(estimate, tokens)))
                return response
            if response.status_code != 429 and response.status_code not in {408, 500, 502, 503, 504}:
                return response
            await response.aread()
            body = response.text.casefold()
            kind = next((label for phrase, label in labels.items() if phrase in body), "unspecified rate limit")
            failure = f"HTTP {response.status_code}"
            if response.status_code == 429:
                failure += f": {kind}"
            retry_after = self.retry_after(response.headers)
            if retry_after is not None:
                failure += f" (Retry-After {retry_after:g} s)"
            self.limit = failure
            delay = max(retry_after or 0, min(30, 2 ** (attempt + 1))) + 2
            if kind.startswith("daily ") or attempt == 4 or monotonic() + delay > self.deadline:
                self.exhausted = True
                return response
            await response.aclose()
            print(f"Groq {failure}. Retrying in {delay:g} s (retry {attempt + 1}/4).", flush=True)
            await asyncio.sleep(delay)


def cache_key(row, metric):
    return metric, json.dumps(metric_input(row, metric), sort_keys=True, ensure_ascii=False)


def verify_configuration(config, output):
    expected = settings(argparse.Namespace(top_k=config["top_k"], judge=config["judge_model"]))
    snapshot = output / "inputs-v1.zip"
    if snapshot.exists():
        with ZipFile(snapshot) as archive:
            digest = hashlib.sha256()
            for name in archive.namelist():
                digest.update(name.encode() + b"\0" + archive.read(name))
            if archive.read("evaluation/benchmark.py") != (ROOT / "evaluation/benchmark.py").read_bytes():
                raise ValueError("The installed judging implementation differs from the original benchmark.")
        expected["input_code_sha256"] = digest.hexdigest()
    if expected != config:
        raise ValueError("Saved inputs, dependencies or model configuration have changed.")


def verify_checkpoints(output, rows):
    snapshot = output / "inputs-v1.zip"
    if not snapshot.exists():
        return
    with ZipFile(snapshot) as archive:
        cases = {case["id"]: case for case in json.loads(archive.read("data/eval_cases.json"))
                 if case["expected_route"] == "retrieval"}
    expected = {(case_id, strategy, mode) for case_id in cases for strategy in ("fixed", "section")
                for mode in (False, True)}
    keys = {(row["id"], row["strategy"], row["rerank"]) for row in rows}
    if keys != expected or len(rows) != len(expected):
        raise ValueError("The archived benchmark requires one checkpoint per case and configuration.")
    for row in rows:
        case = cases[row["id"]]
        if (row["user_input"] != case["user_input"] or row["reference"] != case["reference"]
                or row["retrieved_contexts"] != [hit["text"] for hit in row["hits"]]
                or row.get("generation_status") != "answered" or not row.get("response")):
            raise ValueError(f"Checkpoint inputs or answer are inconsistent for {row['id']}.")
        for metric in METRICS:
            value = row.get(metric)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not 0 <= value <= 1):
                raise ValueError(f"Invalid saved score for {row['id']} and {metric}.")


async def finish(args):
    config = read_json(args.output / "config.json")
    verify_configuration(config, args.output)
    paths = sorted((args.output / "cases").glob("*.json"))
    rows = [read_json(p) for p in paths]
    if not rows:
        raise ValueError("No saved samples. Run evaluation.benchmark first.")
    verify_checkpoints(args.output, rows)
    if args.verify_only:
        counts = {name: sum(row.get(name) is not None for row in rows) for name in METRICS}
        print(f"Verified the original run configuration. Saved cases: {len(rows)}. Scores: {counts}.")
        return
    cache = {}
    pending = []
    reused = 0
    for path, row in zip(paths, rows):
        for name in METRICS:
            if row.get(name) is not None:
                cache[cache_key(row, name)] = (row[name], path.name)
    for path, row in zip(paths, rows):
        for name in METRICS:
            if row.get(name) is not None or not row["retrieved_contexts"]:
                continue
            if name == "faithfulness" and not row.get("response"):
                continue
            key = cache_key(row, name)
            if key in cache:
                row[name], origin = cache[key]
                row["errors"].pop(name, None)
                row.setdefault("judgment_reused_from", {})[name] = origin
                write_json(path, row)
                reused += 1
            else:
                pending.append((path, row, name, key))
    summarize(rows, args.output)
    print(f"Reused {reused} exact inputs. {len(pending)} judgments to finish.", flush=True)
    if not pending:
        return
    key = os.getenv("GROQ_API_KEY") or dotenv_values(ROOT / ".env").get("GROQ_API_KEY")
    if not key:
        raise ValueError("Set GROQ_API_KEY to resume the judge.")
    transport = QuotaTransport(args.wait_hours * 3600)
    async with AsyncOpenAI(api_key=key, base_url=config["judge_endpoint"], max_retries=0,
                           timeout=45, http_client=httpx.AsyncClient(transport=transport)) as client:
        scorers = judge_metrics(client, config["judge_model"])
        for path, row, name, key in pending:
            try:
                if key in cache:
                    value, origin = cache[key]
                    row.setdefault("judgment_reused_from", {})[name] = origin
                else:
                    result = await scorers[name].ascore(**metric_input(row, name))
                    value = float(result.value)
                    if not math.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError("Undefined score")
                    cache[key] = (value, path.name)
                row[name] = value
                row["errors"].pop(name, None)
            except Exception as exc:
                row["errors"][name] = f"Groq {transport.limit}" if transport.exhausted else type(exc).__name__
                print(f"Stopped at {path.stem}/{name}: {row['errors'][name]}", flush=True)
                write_json(path, row)
                summarize(rows, args.output)
                break
            write_json(path, row)
            summarize(rows, args.output)
            print(f"Saved {path.stem}/{name}: {row[name]:.4f}", flush=True)
    valid = Counter(m for row in rows for m in METRICS if row.get(m) is not None)
    print(dict(valid), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/controlled")
    parser.add_argument("--wait-hours", type=float, default=8, help="Maximum elapsed time for quota waits.")
    parser.add_argument("--verify-only", action="store_true", help="Verify local inputs without making API calls.")
    args = parser.parse_args()
    if not math.isfinite(args.wait_hours) or args.wait_hours < 0:
        parser.error("Use a finite, nonnegative wait budget.")
    asyncio.run(finish(args))
