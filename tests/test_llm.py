import asyncio
import json

import httpx
import pytest

from maatu.llm import ChatLLM, LLMConfig, build_messages


def sse(chunks):
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': c}}]})}\n\n" for c in chunks]
    return "".join(lines) + "data: [DONE]\n\n"


def make(handler):
    cfg = LLMConfig(base_url="http://llm/v1")
    client = httpx.AsyncClient(base_url=cfg.base_url, transport=httpx.MockTransport(handler))
    return ChatLLM(cfg, client)


def test_stream_parses_deltas_and_sends_request():
    seen = {}

    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, text=sse(["नम", "स्ते", ""]))

    async def go():
        llm = make(handler)
        return [d async for d in llm.stream([{"role": "user", "content": "hi"}])]

    assert asyncio.run(go()) == ["नम", "स्ते"]
    assert seen["stream"] is True and seen["max_tokens"] == 80


def test_stream_raises_on_http_error():
    async def go():
        llm = make(lambda req: httpx.Response(503, text="overloaded"))
        return [d async for d in llm.stream([])]

    with pytest.raises(RuntimeError, match="503"):
        asyncio.run(go())


def test_build_messages_names_language_and_trims_history():
    cfg = LLMConfig(history_turns=1)
    hist = [{"role": "user", "content": str(i)} for i in range(6)]
    msgs = build_messages(cfg, hist, "ನಮಸ್ಕಾರ", "kn")
    assert "Kannada" in msgs[0]["content"]
    assert len(msgs) == 1 + 2 + 1 and msgs[-1]["content"] == "ನಮಸ್ಕಾರ"
