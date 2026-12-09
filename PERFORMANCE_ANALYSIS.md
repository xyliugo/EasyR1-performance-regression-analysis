# Performance Analysis: Protocol Changes Investigation

Investigation of performance regressions potentially introduced by the data-proto change in
commit `098931530606d22f867fd121b1dcb3225a43661f` (**[misc] fix data proto (#458)**).

Tracking issue: **Performance Regression Analysis: Data Protocol Changes** (#1).
User-reported symptoms: #39 (low GPU utilization ~20%, slow GRPO), #41 (environment/reproducibility).

## Scope of this track (`investigate-protocol-changes`)

Focus on `verl/protocol.py` and `examples/config.yaml` as the primary protocol-related suspects.

### 1. `verl/protocol.py`
- `DataProto.__getstate__` / `__setstate__` serialization (torch.save/load of consolidated `TensorDict`,
  `map_location="cpu"`). Runs on every cross-worker transfer → serialization/CPU overhead per step.
- `DataProto.to(device, non_blocking=False)` — blocking H2D/D2H copies by default.

**Hypothesis:** increased per-step serialization + blocking copies starve the GPUs, producing the
low utilization reported in #39 and amplifying peak memory (OOM) under large multi-modal batches.

### 2. `examples/config.yaml`
- Rollout/actor batching and memory fields (`tensor_parallel_size`, `gpu_memory_utilization`,
  pixel/batch sizing) determine the batch shape that flows through `DataProto`.

## Proposed experiments

1. Baseline step-time & peak-memory with the pre-`0989315` code.
2. Same workload on the post-`0989315` code (current `main`).
3. Toggle `DataProto.to(..., non_blocking=True)` + `torch.cuda.synchronize()` and re-measure.
4. Sweep batch/pixel settings in `examples/config.yaml` to find memory-safe operating points.

## Expected outcome

A concrete, quantified regression report (if any) plus recommended config defaults, posted back to #1.
