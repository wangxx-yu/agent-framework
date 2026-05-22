
## 文件职责：消息管道：工具调用去重、结果批处理等消息预处理
import json
from typing import AsyncGenerator, Callable

Stage = Callable[[AsyncGenerator], AsyncGenerator]


class MessagePipeline:
    def __init__(self):
        self.stages: list[Stage] = []

    def add_stage(self, stage: Stage) -> "MessagePipeline":
        self.stages.append(stage)
        return self

    async def process(self, source: AsyncGenerator) -> AsyncGenerator:
        stream = source
        for stage in self.stages:
            stream = stage(stream)
        async for event in stream:
            yield event


async def deduplicate_tool_calls(source: AsyncGenerator) -> AsyncGenerator:
    seen = set()
    async for event in source:
        if event["type"] == "tool_call":
            args = event.get("args", {})
            key = (
                event["name"],
                json.dumps(args, sort_keys=True, ensure_ascii=False, default=str),
            )
            if key in seen:
                continue
            seen.add(key)
        yield event


async def collect_tool_results(source: AsyncGenerator) -> AsyncGenerator:
    batch = []
    async for event in source:
        if event["type"] == "tool_result":
            batch.append(event)
        else:
            if batch:
                yield {"type": "tool_results_batch", "results": batch}
                batch = []
            yield event
    if batch:
        yield {"type": "tool_results_batch", "results": batch}
