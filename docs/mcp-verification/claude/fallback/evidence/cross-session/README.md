# SVHN MCP cross-session verification evidence

Compare inference decisions, runtime separation, process-local accounting, tool discovery, and preservation of the original persisted configuration.

- Session A uses svhn-fallback. See the [reviewed enabled evidence](../fallback-enabled/README.md) and imported Claude Code session 4f44d127-b4eb-41b7-9f59-5436f60277a7.
- Session B uses svhn-no-fallback. See the [reviewed disabled evidence](../fallback-disabled/README.md) and imported Claude Code session e862f9f7-9f00-47fe-ab68-7448de11c5b6.

Source pointers use 1-based original JSONL lines, including non-message records. Recorded tool responses are kept separate from calculations and current repository corroboration.

| Evidence | Coverage |
|---|---|
| [01-inference-comparison.json](01-inference-comparison.json) | Exact responses for both fixtures. Archived image bytes match across sessions for each fixture. |
| [02-runtime-isolation.json](02-runtime-isolation.json) | Six A and two B runtime snapshots, with A's final recheck ordered after B's final reads. |
| [03-observability-comparison.json](03-observability-comparison.json) | Seven A and two B metrics snapshots. Counter and latency checks accompany original responses. |
| [04-configuration-preservation.json](04-configuration-preservation.json) | Expected persisted row, evidence gap, and separately labeled runtime and current launcher evidence. |
| [05-tool-discovery-comparison.json](05-tool-discovery-comparison.json) | Eight A and five B distinct historical tool references. Eleven current registrations listed separately. |

## Scenario comparison

| Fixture | Session A | Session B |
|---|---|---|
| Digit 3 | cnn accepted 3 at 0.9999980926513672, without fallback or review. | Identical recorded response. |
| Digit 8 | cnn_1 accepted 8 at 0.9999998807907104 following primary_low_confidence, without review. | cnn returned tentative 8 at 0.818678081035614, status uncertain, with human review required. |

The digit-8 case shows confidence recovery through fallback. A did not expose the primary candidate or score. A review flag does not establish a completed review. Confidence is not classification accuracy, and identical architecture summaries do not establish identical model weights.

## Runtime and observability findings

The processes had distinct runtime IDs and PIDs and each retained stable diagnostic fields with an active threshold of 0.9. A's final recheck on December 4, 2026 UTC followed B's predictions and final reads. All nine A metrics and all runtime debug fields matched A's preceding snapshots. This supports isolation for the observed runtime identities and counters. It does not test every mutable subsystem or restart durability.

A ended with two accepted requests and one fallback out of two. B ended with one accepted and one uncertain out of two, with zero fallback uses. Counters and latency arithmetic reconcile. B's archive does not identify the slower request. These two selected fixtures do not establish production fallback rates or latency.

## Configuration preservation and unavailable evidence

The request supplied an expected persisted row of cnn at 0.93, updated 2026-10-17 17:02:03. No original read-only database output was located to verify that row or its preservation, and no database query was run. Stable runtime values of 0.9 and distinct current launcher state directories do not establish preservation of that separate record.

The targeted discovery records do not verify the reported full historical tool counts. The current static registration count is 11 and is labeled as current implementation evidence.

## Redactions and omissions

Large Base64 image arguments, personal absolute paths, temporary runtime paths, and unrelated launcher fields are excluded. Relative fixture paths, original response fields and values, runtime identifiers, and source lines are retained. Duplicate imported discovery references are listed but not repeated. Credentials and authentication tokens are excluded.
