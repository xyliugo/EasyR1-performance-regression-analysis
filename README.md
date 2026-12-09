# EasyR1 — Performance Regression Analysis Workspace

This repository is a dedicated, issues-enabled workspace used to systematically investigate
potential performance regressions introduced by the data-proto change in commit
`098931530606d22f867fd121b1dcb3225a43661f` (**[misc] fix data proto (#458)**).

The commit touched the following files:

- `verl/protocol.py`
- `examples/config.yaml`
- `verl/trainer/ray_trainer.py`
- `verl/workers/fsdp_workers.py`
- `examples/qwen2_5_vl_32b_geo3k_grpo.sh`

## Investigation tracks

| Branch | Focus |
| --- | --- |
| `investigate-protocol-changes` | Protocol-related performance issues |
| `investigate-batch-processing` | Batch processing performance issues |
| `investigate-memory-usage` | Memory utilization performance issues |

See the tracking issue **"Performance Regression Analysis: Data Protocol Changes"** and its sub-issues.
