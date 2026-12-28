# SVHN MCP verification evidence

This extract covers the fallback-enabled Claude Code session against the recorded **svhn-fallback** MCP alias. It preserves the order of calls within each collection. To merge the collections into one timeline, sort by call source line. The primary source is the original imported Claude Code conversation, session ID **4f44d127-b4eb-41b7-9f59-5436f60277a7**. References are 1-based JSONL line numbers in that original conversation, including non-message records.

| File | Scenario | Original evidence |
|---|---|---|
| [01-configuration.json](01-configuration.json) | Active inference configuration, repeat read, and model architecture summary | Calls at lines 40, 53, 203. Current launcher values are in a separate corroboration section. |
| [02-runtime-identity.json](02-runtime-identity.json) | Initial, intermediate, post-rejection, and final runtime identity | Six runtime debug results for calls at lines 66, 122, 168, 179, 247, 259. |
| [03-inference-results.json](03-inference-results.json) | Digit 3 primary acceptance and digit 8 alternate CNN acceptance | Calls at lines 112, 153. Sample paths are corroborated by the recorded image-encoding commands. |
| [04-inference-metrics.json](04-inference-metrics.json) | Baseline, post-prediction, repeat, pre-rejection, post-rejection, and final counters and latency | Seven snapshots for calls at lines 84, 121, 167, 178, 206, 246, 258. |
| [05-agent-reasoning.md](05-agent-reasoning.md) | Multi-tool prompt, historical data, decision analysis, and engineering clarifications | Prompt at line 197, direct tool results at lines 208–209, selected replies at lines 162, 218, 241. |
| [06-invalid-input-results.json](06-invalid-input-results.json) | Malformed Base64 and valid Base64 containing non-image text | Calls at lines 223 and 232, with recorded error envelopes at lines 224 and 233. M05 and M06 bracket both calls. |

## Evidence limits

- The archived fallback result reports a low-confidence primary decision but supplies neither the primary score nor its digit. The session contains no accepted-threshold boundary case, review-required decision, or model execution failure.
- The transcript provides metrics before and after the two invalid calls. There is no snapshot between them. The recorded errors supply text and an error flag, with no structured error code.
- The runtime observations concern a single process. Cross-server results, restart durability, and exact fallback-model evaluation provenance are outside this extract. The recorded 0.5 fallback rate describes two counted requests.
- Current configuration is corroboration only. Historical response objects do not expose a separate fallback threshold.

## Redactions and omissions

- The two large Base64 PNG arguments are omitted. Their original argument name, call locations, and relative sample paths are retained. The short invalid inputs are preserved exactly.
- Personal absolute paths and temporary runtime paths are excluded, including the launcher model/state paths and the transcript's storage location. The selected launcher settings do not include credentials. Recorded response values and error contents are preserved.
- Markdown contains selected verbatim excerpts rather than an entire transcript. The successful response JSON is reindented, including JSON extracted from single-text-block runtime responses. Provenance and scenario annotations sit outside the original response objects.
