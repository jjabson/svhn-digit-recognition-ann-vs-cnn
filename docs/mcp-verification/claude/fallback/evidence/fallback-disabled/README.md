# SVHN MCP verification evidence

This extract covers the fallback-disabled Claude Code session against the recorded **svhn-no-fallback** MCP alias. The primary source is the original imported Claude Code conversation, session ID **e862f9f7-9f00-47fe-ab68-7448de11c5b6**. References use 1-based line numbers in its JSONL, including non-message records. Sort each collection by call source line to merge the timeline.

| File | Scenario | Original evidence |
|---|---|---|
| [01-configuration.json](01-configuration.json) | Active primary model and architecture, with separate current launch corroboration | Calls 51 and 54, results 56 and 64 |
| [02-runtime-identity.json](02-runtime-identity.json) | Initial R01 and final R02 runtime identity | Calls 52 and 136, results 59 and 139 |
| [03-inference-results.json](03-inference-results.json) | Digit 3 primary acceptance and digit 8 primary abstention | Calls 99 and 117, results 100 and 118. Sample requests 72 and 108, encoding calls 84 and 111 |
| [04-inference-metrics.json](04-inference-metrics.json) | Initial M01 and final M02 counters and latency | Calls 53 and 135, results 62 and 137 |
| [05-agent-reasoning.md](05-agent-reasoning.md) | Selected prompts, interpretations and engineering clarifications | Prompts 6, 72, 108 and 132. Replies 128 and 143 |

## Evidence limits

- Tool discovery appears at lines 36–37 and 82–83. The session has one config read, one architecture read, two runtime reads, two metrics reads and two predictions.
- No intermediate runtime or metrics snapshot appears between the predictions. The historical reply's expected totals are commentary. The last observed snapshot is M02.
- Neither prediction used fallback. The current launch settings explicitly disable it. Historical tool responses do not expose the effective fallback-enabled setting.
- Matching runtime IDs and PIDs support continuity for one observed process. Live cross-server isolation and restart durability were not exercised.
- The record supplies no invalid-input test, completed human review, or end-to-end MCP timings. The two fixtures do not support representative evaluation or benchmarking.

## Redactions and omissions

- Both large Base64 request arguments and the matching shell output are omitted. The argument field name, relative fixture paths and original line references are retained.
- Personal absolute paths, temporary runtime paths, local transcript storage locations, and unrelated launcher and transcript material are excluded. Credential and authentication fields are excluded from corroboration.
- Markdown quotes are selected message excerpts. Full messages, duplicate request-blob copies, and unrelated conversation metadata are omitted. Response JSON is reindented and the runtime text envelopes are unwrapped. Original response keys and values are retained.
