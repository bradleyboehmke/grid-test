# Config

The choices labs change.

| File | Holds |
|---|---|
| `operators.yaml` | The six operators: EIA code, time zone, weather point, and whether each counts in the promotion gate |
| `model.yaml` | The model's fixed LightGBM settings and the holdout length, which is also the promotion gate's window |
| `validation.yaml` | Raw validation: each operator's plausible demand, the SRP forecast check, and the batch rules that stop the pipeline |
| `gate.yaml` | The promotion gate: how much worse any gated operator may get than under the champion |
| `monitoring.yaml` | How many recent target days the daily drift and performance reports look at |
| `review.yaml` | The review queue's threshold: how far the model forecast may be from the operator forecast before a person reviews the day |
