# Selected agent reasoning

Line references use the original Claude Code JSONL identified in [README.md](README.md). Quoted passages are original message excerpts. A quote can contain an inference or an overstatement. Recorded tool payloads and current engineering clarifications are separated below.

## Original user prompt (line 197, excerpt)

> Using only the svhn-fallback MCP server, execute the following read-only tools now:
>
> 1. get_model_summary
> 2. get_digit_metrics with digit=8
> 3. get_evaluation_insights
> 4. get_inference_metrics

The remainder of the prompt requested integrated analysis of fallback, class metrics, evaluation provenance, and the limits of the sample fallback rate.

## Recorded tool responses

See the architecture object in [01-configuration.json](01-configuration.json), call line 203, and the metrics snapshot M05 in [04-inference-metrics.json](04-inference-metrics.json). The two historical evaluation payloads below are taken directly from their recorded tool results.

### get_digit_metrics

Recorded name: `mcp__svhn-fallback__get_digit_metrics`. Call line 204, result line 208. Arguments: `{"digit": 8}`.

```json
{"class_label":8,"precision":0.931939319393194,"recall":0.9470833333333334,"f1_score":0.9394502996486878,"support":2400}
```

### get_evaluation_insights

Recorded name: `mcp__svhn-fallback__get_evaluation_insights`. Call line 205, result line 209. Arguments: `{}`.

```json
{"best_class":{"class_label":0,"precision":0.9786962079250107,"recall":0.9570833333333333,"f1_score":0.9677691173372657,"support":2400},"worst_class":{"class_label":3,"precision":0.9615384615384616,"recall":0.9166666666666666,"f1_score":0.9385665529010239,"support":2400},"most_common_misclassification_true":3,"most_common_misclassification_predicted":5,"most_common_misclassification_count":73}
```

## Original Claude Code response excerpts

### Fallback and primary confidence (lines 162 and 218)

Selected row from the original decision table:

```
| `confidence` | `0.9999998807907104` | The fallback model's confidence, about 100%, well above the 0.9 threshold |
```
> **What's missing:** the response doesn't show what the primary model predicted or how confident it was. It could have predicted 8 with low confidence or a different digit entirely; the data doesn't say. For comparison, the digit-3 request stayed on `cnn` at 0.999998 confidence without using the fallback.

### Architecture, digit comparison, and rate (line 218)

> - `get_model_summary` says it describes the "model currently used for inference," but it returns `model_name: "sequential"`. That looks like a default architecture name, not `cnn` or `cnn_1`. It reports 17 layers, 164,362 parameters, 32×32×1 grayscale input and 10 output classes.

> - Digit 8's F1 is only about 0.0009 above the worst digit's and about 0.028 below the best digit's. Digit 8 is near the bottom.

> **What the tools showed:** it's 1 fallback in 2 requests, both made in this session from hand-picked sample images.

### Interpretation before the post-rejection read (line 241)

> **Not yet checked:** as with the last test, I don't know whether either rejected request was counted in the inference metrics. A `get_inference_metrics` call would answer that. Still at 2 attempts and 0 failed would mean both were rejected before reaching the inference service. I haven't run it because this test didn't authorize it.

## Engineering clarifications

- The historical tool configuration exposes the 0.90 primary threshold. Current fallback launch configuration separately specifies 0.98, which is wired into the policy in the current repository. The accepted fallback score exceeds both. The transcript does not verify the historical fallback threshold boundary or reveal the primary digit or confidence for the digit-8 request.
- Current evaluation code ranks best and worst by F1 and obtains results from the persisted historical comparison. The architecture name and historical outputs provide no exact link to the live weights or a fallback-model evaluation. One per-input confidence is not a measured accuracy. One fallback among two recorded requests is not a production rate.
- Snapshots M05, M06, and M07 are identical. These readings show no change in reported inference accounting. Current code catches malformed Base64 in the MCP adapter. Decoded non-image input can reach the inference service before rejection and before decision metrics are recorded. The snapshots do not prove that neither error entered the service or that separate rejection logs were absent.
