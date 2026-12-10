# Performance Analysis: Protocol Changes Investigation

Investigation of performance regressions potentially introduced by the data-proto change in
commit `098931530606d22f867fd121b1dcb3225a43661f` (**[misc] fix data proto (#458)**).

Tracking issue: **Performance Regression Analysis: Data Protocol Changes** (#1).
User-reported symptoms: #39 (low GPU utilization ~20%, slow GRPO), #41 (environment/reproducibility).

## Scope of this track (`investigate-protocol-changes`)

The commit is small — 22 changed lines across 5 files — so the whole diff is auditable.
This track covers the two protocol-adjacent files, `verl/protocol.py` and `examples/config.yaml`.

### 1. `verl/protocol.py` — `DataProto.__getstate__` (+6 / −4)

The diff replaces the in-place serialization preparation with a local copy:

| | |
| --- | --- |
| before | `self.batch = self.batch.contiguous()` then `self.batch = self.batch.consolidate()`, then `torch.save(self.batch, buffer)` |
| after | `batch_to_save = self.batch.contiguous()`, `batch_to_save = batch_to_save.consolidate()`, `else: batch_to_save = None`, then `torch.save(batch_to_save, buffer)` |

The `buffer = io.BytesIO()` line also moved above the branch.

**Why this is a regression suspect.** The change is a correctness fix — pickling no longer
mutates the caller's `TensorDict` (previously `consolidate()` rewrote `self.batch` as a side
effect of any pickle, i.e. of every Ray transfer). But it moves the cost onto the transfer path:
each cross-worker `DataProto` transfer now materializes an *additional* contiguous + consolidated
copy of the whole batch before `torch.save`, while the source object keeps its original layout.
Copy cost and peak host memory therefore scale with batch size, and pickling sits on the critical
path of every actor ↔ rollout ↔ reward exchange.

`DataProto.to(device, non_blocking=False)` is **not modified by this commit** — it is already
blocking before and after. It is a co-factor worth testing (sub-issue "non blocking false by
default"), not a change introduced here.

### 2. `examples/config.yaml` (+2 / −2)

The actual hunk is the two actor micro-batch sizes, not the rollout block:

| Key | Before | After |
| --- | --- | --- |
| `worker.actor.micro_batch_size_per_device_for_update` | `4` | `1` |
| `worker.actor.micro_batch_size_per_device_for_experience` | `16` | `2` |

**Why this matters more than it looks.** With `worker.actor.global_batch_size: 128`, the update
pass goes from ~32 to ~128 micro-batches per global step and the experience (log-prob) pass from
~8 to ~64. That is 4× and 8× more forwards/backwards and kernel launches for identical
mathematical work, which is exactly the shape of a throughput regression that shows up as low GPU
utilization (cf. #39) rather than as an error. It is also a plausible cause of the OOM relief that
motivated the patch, so lowering it trades memory for speed.

### 3. Other files touched (out of scope for this branch)

`verl/trainer/ray_trainer.py` (+2/−2), `verl/workers/fsdp_workers.py` (+1/−1),
`examples/qwen2_5_vl_32b_geo3k_grpo.sh` (−2).

## Proposed experiments

1. Baseline step time, samples/s and peak host+device memory at `cb9166c` (parent).
2. Same workload at `0989315` (this commit) with the shipped defaults.
3. Hold the protocol fixed and restore only the config hunk (`4` / `16`) to separate the config
   effect from the `__getstate__` effect.
4. Toggle `DataProto.to(..., non_blocking=True)` + `torch.cuda.synchronize()` and re-measure.
5. Sweep pixel/batch settings to locate memory-safe operating points.

## Expected outcome

A quantified report isolating the config hunk from the serialization hunk, with recommended
defaults, posted back to #1.
