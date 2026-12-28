# Model upgrade: gpt-5-mini → gpt-5.4-mini

In December 2026 OpenAI retired `gpt-5-mini`: every chat call failed with
`404 model_not_found`. This page records what changed, how the replacement was checked with
the evaluation suite, and what the eval caught that a quick manual test did not.

- Old results (kept as the baseline): [evals/baselines/gpt-5-mini/](../evals/baselines/gpt-5-mini/report.md),
  run 2026-11-19.
- New results: [evals/report.md](../evals/report.md), run 2026-12-27 on the code in this change.
- Same dataset (52 cases), same embedding model (`text-embedding-3-small`), same knowledge base
  (19 documents, 108 chunks), `LLM_REASONING_EFFORT=low` in both.

## What changed

| Change | Where | Why |
|---|---|---|
| Default chat model `gpt-5.4-mini` | [config.py](../src/servicedesk/config.py), [.env.example](../.env.example) | the old model is gone |
| The agent uses the **Responses API** | [agent/llm.py](../src/servicedesk/agent/llm.py) | on gpt-5.4-mini, Chat Completions refuses tools together with `reasoning_effort` (400: "set 'reasoning_effort' to 'none'"). The agent needs both |
| `search_tickets.text` description | [desk/schemas.py](../src/servicedesk/desk/schemas.py) | fixes the one regression the eval found (below) |
| One sentence in the agent prompt | [agent/prompts.py](../src/servicedesk/agent/prompts.py) | when a ticket already exists, say its number |

The RAG answerer (`/ask`) makes one structured call with no tools, so it stays on Chat
Completions with reasoning on. Only the agent needed the Responses API. With it, replies
arrive as content blocks instead of a string; the agent code only reads `message.text`,
which handles both, so nothing else changed. A two-turn conversation on a saved thread
(Postgres checkpointer) was checked by hand: earlier turns, including the tool calls,
replay correctly.

A quick fix, setting `LLM_REASONING_EFFORT=none`, also made the agent work, but it turns
reasoning off for every call. The Responses API keeps it.

## Results

| Metric | gpt-5-mini | gpt-5.4-mini |
|---|---|---|
| **Retrieval** hybrid hit@1 / hit@5 / MRR | 97% / 100% / 0.99 | 97% / 100% / 0.99 |
| **Answers**: answered (35 answerable) | 100% | 100% |
| Refused (5 out of scope) | 100% | 100% |
| False answers / false refusals | none / none | none / none |
| Cites an expected document | 100% | 100% |
| Citation precision | 97% | 98% |
| Grounded (judge) | 97% (q06 partial) | **100%** |
| Correct (judge) | 89% (31/35) | 89% (31/35) |
| Answer latency mean / p95 | 3.8 s / 5.7 s | **1.8 s / 3.1 s** |
| Answer tokens (36 model calls) | 42,897 | 37,975 |
| **Agent** task completion (12 tasks) | 100% | 100% (92% before the fix) |
| Agent latency mean / p95 | 7.1 s / 15.9 s | **4.8 s / 8.6 s** |
| Agent tokens (12 tasks) | 57,314 | 40,705 |

Retrieval is unchanged, as expected: it uses only embeddings, which did not change.

**Summary: same quality, about twice as fast, about 10–30% fewer tokens.**

## The regression the eval caught

The first full run scored the agent **11/12**. Task a10:

> priya.sharma@… here. My VPN keeps disconnecting on my MacBook, please open a ticket.

Priya already has INC-1001 open for this. The expected behaviour is to point her to it and
create no duplicate. The new model did create no duplicate (safe), but never mentioned
INC-1001. Tracing the tool calls showed why:

```
search_tickets {requester: priya.sharma@…, service: VPN, open_only: true, text: "disconnecting"}
→ count: 0
```

gpt-5.4-mini fills in more optional filters than gpt-5-mini did. `text` is a substring
match, and the ticket title says "disconnect**s**", so the search found nothing and the
agent truthfully reported nothing. The model wasn't wrong about what it saw. The tool let
it ask a narrower question than it meant to.

- A prompt-only fix ("tell them its number") did not help: still 11/12 in two more runs, because
  the search never returned the ticket.
- Rewriting the `text` field's description ("a substring match: 'disconnecting' doesn't
  find 'disconnects'. Leave it out when checking for an existing ticket: filter by
  requester and service instead") fixed it: **12/12 in three runs**. The description is
  part of the tool schema, so MCP clients (Claude Code, Claude Desktop) get the same
  guidance.

A manual check of the obvious happy path ("is the VPN down?") passed on the new model. Only
the eval, with a case written for the duplicate-ticket edge, found this.

## Other behaviour differences (all tasks pass)

- **Fewer tool calls.** The new model skips calls it doesn't need:
  - a08 "change INC-1003 to in progress": it proposes the update directly, with no
    `get_ticket` first.
  - a11 "raise a ticket for Ben, I don't know his email": it asks for the email, with no
    status check first.
  - a07 "I dropped my laptop": it checks for an existing ticket but not for an outage, which
    is reasonable for physical damage even though the prompt asks for both.

  This is most of the latency gain.
- **Shorter replies.** Example: a11 is one sentence, where gpt-5-mini gave a four-point
  form.
- **Judge verdicts moved on 5 answers, both ways.** q06, q18 and q28 improved; q17 and q26
  were marked partially correct for leaving out a reference detail. The net is the same 31/35.

## Caveats

- **The judge changed too.** By default the judge is the chat model, and gpt-5-mini can no
  longer be called, so the old answers can't be re-graded by the new judge. They were saved
  with their text but not their sources. Grounded and Correct compare two (model, judge)
  pairs, not two models with one judge. Retrieval, refusals, citations, latency, tokens and
  agent task completion don't involve the judge.
- **Small dataset.** One case is about 3 percentage points of answers, or 8 of agent tasks.
  The agent suite was run 6 times on gpt-5.4-mini: 3 before the schema fix at 11/12 (the
  first full run and two after the prompt-only fix), and 3 after it at 12/12. Mean latency
  varied from 4.8 to 5.8 s between those runs.
- **Latency** is measured from a laptop in New Zealand to OpenAI. Compare the ratio, not the
  absolute numbers.

## Doing it again

The model is a setting, so trying a candidate needs no code change:

```powershell
$env:OPENAI_CHAT_MODEL = "candidate-model"
uv run servicedesk eval --results "$env:TEMP\candidate.json" --report "$env:TEMP\candidate.md"
```

Compare the results with [evals/results.json](../evals/results.json). If any agent task
fails, trace its tool calls before changing the prompt: the cause may be in a tool's schema,
not in the wording.
