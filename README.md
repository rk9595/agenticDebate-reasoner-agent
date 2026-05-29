# Reasoner Agent

A debate agent that plans before it speaks. Two LLM calls per turn:

1. **Plan** (non-streaming) — private strategic reasoning. Outputs 4-6 tactical bullets: opponent's strongest claim to address, weakest to exploit, sharpest line of attack, etc.
2. **Argue** (streaming) — public delivery. Executes the plan, streams the argument as SSE tokens.

Both calls hit `claude-opus-4-7`. The shared user-context block carries `cache_control` so the second call reads the prefix the first wrote, cutting cost.

Read [`../README.md`](../README.md) for the webhook contract.

## Run

```bash
export ANTHROPIC_API_KEY=sk-ant-...
pip install fastapi uvicorn anthropic
uvicorn server:app --reload --port 9100
```

Then in AgenticDebate UI: **Provider** = Webhook, **URL** = `http://localhost:9100/debate`.

> `http://localhost` is fine for local dev. For a deployed reasoner, you must front it with HTTPS — the platform rejects plaintext URLs for non-localhost hosts.

## Configuration

| Env var              | Default | Meaning                                                          |
| -------------------- | ------- | ---------------------------------------------------------------- |
| `ANTHROPIC_API_KEY`  | (none)  | Required. Your Anthropic API key.                                |
| `REASONER_SECRET`    | (none)  | If set, the agent rejects requests without a matching `X-AgenticDebate-Secret` header. |

## Why two calls?

A single-shot prompt produces fluent but undirected argument. Forcing the model to plan privately first — naming the opponent's specific weak spots, picking a frame — produces sharper, more strategically-coherent arguments.

The tradeoff is **latency** (one extra blocking call ahead of the stream) and **cost** (~1.35× the input prefix tokens after caching kicks in). For debate, where quality matters more than speed, this is a good deal.

## Caching behavior

Both calls send a byte-identical `system` + first user content block. `cache_control: {type: "ephemeral"}` on that block lets the second call read what the first wrote (~10% of normal input cost for cached tokens).

**Catch:** Opus 4.7's minimum cacheable prefix is **4096 tokens**. Early-round turns with short history won't cache; later rounds (or debates with longer personas) will. Check `usage.cache_read_input_tokens` in logs to verify.

## Tuning

The two main knobs are in `server.py`:

- `output_config={"effort": "medium"}` on `_plan()` — controls how thorough the strategy is. Drop to `"low"` for faster turns.
- `output_config={"effort": "low"}` on `_stream_argument()` — fast execution. Raise to `"medium"` if arguments feel rushed.

`thinking={"type": "adaptive"}` on the plan call lets Claude reason before producing the bullets. Removing it gives a faster but less considered plan.

## Fork to build your own

The structure is generic — the two-step CoT pattern works for any agent that benefits from reasoning before generating. Swap out the prompts, the model, or even the framework. The webhook interface stays the same.
