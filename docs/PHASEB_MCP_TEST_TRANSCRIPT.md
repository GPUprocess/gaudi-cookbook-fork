# Phase B — Live GaudiGrimoire MCP Test Through Turnstone (TESTED)

**Date:** 2026-12-07 · **Actor:** setup agent (A5.5) · **Label:** TESTED

## What was tested
A minimal read-only Research workstream was spawned through the Turnstone REST API
(`POST /v1/api/workstreams/new`) and instructed to make exactly one live
`mcp__GaudiGrimoire__search` call, then report. The workstream used:
- model `GLM53flash` (deliberately NOT Qwen — the setup agent runs on Qwen, so a Qwen
  worker would compete with the live session and risk interruption),
- persona `gaudi-research` (read-only: no bash, no G2 SSH, no fork-git → safe during setup),
- skill `research`, `auto_approve: true`, `kind: interactive`.

## Result
- **The live MCP call SUCCEEDED through Turnstone's own client** (the 224-registered
  `GaudiGrimoire` MCP server, `auth_type=static`, bearer key in `headers`, independent of
  the 222 `.env` the 222-side battery used).
- Tool: `mcp__GaudiGrimoire__search` · args `{"compact": true, "query": "Gaudi 2 HL-225 HBM capacity per card"}`
- Result: `{"ok": true, "tool": "search", "query": "Gaudi 2 HL-225 HBM capacity per card",
  "k": 10, "mode": "hybrid", "count": 10, "index_empty": false, ...}` (10 results, hybrid mode).
- **No HTTP 403** — the GaudiGrimoire server did not block the Turnstone client's User-Agent.
  (The server 403s default Python `User-Agent`s; Turnstone's MCP client was accepted.)

## Phase C evidence — the soft approval gate
The judge (intent validation) produced a verdict on the MCP call:
```json
{"risk_level": "medium", "recommendation": "review", "confidence": 0.7,
 "tier": "heuristic", "reasoning": "External MCP tool invocation requires review."}
```
So the **soft approval gate is present** (external MCP calls are flagged medium/review).
In this test the workstream's `auto_approve: true` overrode it, so the call proceeded.
This confirms the Phase C model: **trusting (auto-approve) removes the soft gate; the tool
allowlists remain; the human-approval-list prompts are the control.** A *non-trusted*
workstream (auto-approve off) would block on this same call pending an explicit approve.

## Workstream lifecycle
- create → `ws_id=1b24f911f043471cae0ccd3bb2f9e20a` (200)
- background turn ran (assistant tool_call → tool result `ok:true`)
- close → `{"status": "ok"}`

## Conclusion
The G2 agents (Research/Reviewer/Implementation via the gaudi personas) can reach
GaudiGrimoire through Turnstone's own MCP client. No fix was required (no 403, valid key).
The 403 User-Agent risk named in the assignment is NOT a problem for this client.
