from __future__ import annotations

import pytest

from messages.pipeline import collect_tool_results, deduplicate_tool_calls


async def _source(events):
    for event in events:
        yield event


@pytest.mark.asyncio
async def test_deduplicate_tool_calls_normalizes_argument_order():
    events = [
        {"type": "tool_call", "name": "search", "args": {"query": "x", "limit": 1}},
        {"type": "tool_call", "name": "search", "args": {"limit": 1, "query": "x"}},
        {"type": "done"},
    ]

    result = [event async for event in deduplicate_tool_calls(_source(events))]

    assert result == [
        {"type": "tool_call", "name": "search", "args": {"query": "x", "limit": 1}},
        {"type": "done"},
    ]


@pytest.mark.asyncio
async def test_collect_tool_results_batches_contiguous_results():
    events = [
        {"type": "tool_result", "id": "1"},
        {"type": "tool_result", "id": "2"},
        {"type": "done"},
    ]

    result = [event async for event in collect_tool_results(_source(events))]

    assert result == [
        {
            "type": "tool_results_batch",
            "results": [
                {"type": "tool_result", "id": "1"},
                {"type": "tool_result", "id": "2"},
            ],
        },
        {"type": "done"},
    ]
