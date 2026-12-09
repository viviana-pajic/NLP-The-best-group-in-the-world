import unittest
from unittest.mock import AsyncMock, patch

import httpx

from evaluation.resume_judge import QuotaTransport, cache_key


class ResumeTests(unittest.IsolatedAsyncioTestCase):
    def test_exact_key_respects_evidence_order_and_answer(self):
        row = dict(user_input="What quantity?", response="2 g", reference="2 grams", retrieved_contexts=["a", "b"])
        self.assertNotEqual(cache_key(row, "context_precision"),
                            cache_key({**row, "retrieved_contexts": ["b", "a"]}, "context_precision"))
        self.assertEqual(cache_key(row, "context_recall"),
                         cache_key({**row, "response": "other"}, "context_recall"))
        self.assertNotEqual(cache_key(row, "faithfulness"), cache_key({**row, "response": "other"}, "faithfulness"))

    async def test_temporary_wait_preserves_request_and_stops_at_budget(self):
        request = httpx.Request("POST", "https://example.invalid", json={"test": True})
        limited = httpx.Response(429, headers={"retry-after": "6"}, text="Rate limit on tokens per minute")
        allowed = httpx.Response(200, json={"usage": {"total_tokens": 400}})
        async with QuotaTransport(400) as transport:
            with patch.object(httpx.AsyncHTTPTransport, "handle_async_request",
                              new=AsyncMock(side_effect=[limited, allowed])) as call:
                with patch("evaluation.resume_judge.asyncio.sleep", new=AsyncMock()) as wait:
                    self.assertIs(await transport.handle_async_request(request), allowed)
                    self.assertEqual(call.await_count, 2)
                    wait.assert_awaited_once_with(8)
        async with QuotaTransport(0) as transport:
            with patch.object(httpx.AsyncHTTPTransport, "handle_async_request", new=AsyncMock(return_value=limited)):
                self.assertIs(await transport.handle_async_request(request), limited)
                self.assertTrue(transport.exhausted)
                self.assertEqual(transport.limit, "HTTP 429: tokens per minute (Retry-After 6 s)")

    async def test_daily_quota_stops_without_waiting(self):
        request = httpx.Request("POST", "https://example.invalid", json={"test": True})
        limited = httpx.Response(429, headers={"retry-after": "197"}, text="Rate limit on tokens per day")
        async with QuotaTransport(400) as transport:
            with patch.object(httpx.AsyncHTTPTransport, "handle_async_request",
                              new=AsyncMock(return_value=limited)) as call:
                self.assertIs(await transport.handle_async_request(request), limited)
                self.assertEqual(call.await_count, 1)
                self.assertTrue(transport.exhausted)
