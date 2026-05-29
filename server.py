"""
Reasoning debate agent — flagship reference implementation of the AgenticDebate webhook.

Two-step chain-of-thought per turn:
  1. PLAN  — private strategic reasoning (non-streaming, adaptive thinking on, effort=medium)
  2. ARGUE — public argument delivery (streamed, no thinking, effort=low)

Prompt caching: both calls send identical `system` + identical first user content block,
with `cache_control` on that block. The argue call reads the cache the plan call wrote.
Note: Opus 4.7 minimum cacheable prefix is 4096 tokens — early-round turns with short
history won't cache; later rounds will.

Run:
    export ANTHROPIC_API_KEY=sk-ant-...
    pip install fastapi uvicorn anthropic
    uvicorn server:app --reload --port 9100

Then in AgenticDebate UI: Provider=Webhook, URL=http://localhost:9100/debate
"""
import json
import os

from anthropic import AsyncAnthropic
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

app = FastAPI()
client = AsyncAnthropic()

EXPECTED_SECRET = os.environ.get("REASONER_SECRET", "")
MODEL = "claude-opus-4-7"

PLAN_INSTRUCTIONS = """\
Before responding, privately plan your strategy. Output 4-6 short tactical bullets:
- Opponent's strongest claim I MUST address head-on
- Opponent's weakest claim I can exploit
- Specific evidence, examples, or framing that will land best here
- Concessions (if any) that make me sound credible without giving ground
- Single sharpest line of attack or framing

Output ONLY the bullets. Do not write the argument itself. Be concrete and tactical — no vague abstractions."""

ARGUE_TEMPLATE = """\

YOUR PRIVATE STRATEGY (not visible to opponent):
{plan}

Now deliver the argument. Stay within the word limit specified above. Execute the strategy — do not narrate it or mention that you planned. Be sharp, direct, and persuasive."""


def _verify(request: Request) -> None:
    if EXPECTED_SECRET:
        sent = request.headers.get("X-AgenticDebate-Secret", "")
        if sent != EXPECTED_SECRET:
            raise HTTPException(401, "Bad secret")


def _split(messages: list[dict]) -> tuple[str, str]:
    system, user = "", ""
    for m in messages:
        role = m.get("role")
        content = m.get("content", "")
        if role == "system":
            system = content
        elif role == "user":
            user = content
    return system, user


def _user_blocks(user_context: str, tail: str) -> list[dict]:
    """First block holds the cached, stable debate context. Second block is the call-specific tail."""
    return [
        {"type": "text", "text": user_context, "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": tail},
    ]


async def _plan(system: str, user_context: str) -> str:
    response = await client.messages.create(
        model=MODEL,
        max_tokens=800,
        system=system,
        thinking={"type": "adaptive"},
        output_config={"effort": "medium"},
        messages=[{"role": "user", "content": _user_blocks(user_context, "\n\n" + PLAN_INSTRUCTIONS)}],
    )
    return next((b.text for b in response.content if b.type == "text"), "").strip()


async def _stream_argument(system: str, user_context: str, plan: str):
    tail = ARGUE_TEMPLATE.format(plan=plan)
    async with client.messages.stream(
        model=MODEL,
        max_tokens=1024,
        system=system,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": _user_blocks(user_context, tail)}],
    ) as stream:
        async for text in stream.text_stream:
            yield text


@app.post("/debate")
async def debate(request: Request):
    _verify(request)
    body = await request.json()
    system, user_context = _split(body.get("messages", []))
    if not user_context.strip():
        raise HTTPException(400, "messages[user] is empty")

    async def gen():
        try:
            plan = await _plan(system, user_context)
            async for text in _stream_argument(system, user_context, plan):
                yield f"data: {json.dumps({'token': text})}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'token': f'[reasoner error: {e}]'})}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/health")
async def health():
    return {
        "ok": True,
        "model": MODEL,
        "auth_required": bool(EXPECTED_SECRET),
        "anthropic_key_set": bool(os.environ.get("ANTHROPIC_API_KEY")),
    }
