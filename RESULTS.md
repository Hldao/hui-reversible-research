# Hui reversible Transformer GPU benchmarks

This page is the short guide to what the public release can support. The full numeric records remain in [`paper/data/audited-results.json`](paper/data/audited-results.json), [`paper/data/a800-results.json`](paper/data/a800-results.json), and [`paper/data/extended-audit.json`](paper/data/extended-audit.json).

[中文实验结果](RESULTS.zh-CN.md)

## Can reversible training reproduce across RTX 5090 devices?

The archived 124M Phase 1 experiment ran four arms on each of four distinct RTX 5090 GPUs. All 16 runs completed 8,192 training tokens, with sequence length 512, batch size 2, eight optimizer steps, seed 7 and frozen commit `b68f29e06f7d9807d4ababec32a6f16d423c8d00`. Final validation NLL matched across devices within each arm.

| Arm | Training path | Final validation NLL |
| --- | --- | ---: |
| B | Standard Transformer with activation checkpointing | 10.641054 |
| C | Hybrid75 with ordinary backward | 10.549279 |
| D | Hybrid75 with reversible reconstruction and checkpointing on standard layers | 10.549239 |
| H | Hybrid75 with FP32 inverse reconstruction | 10.549239 |

The [per-run reproduction matrix](paper/data/rtx5090-phase1-reproduction.csv) lists anonymized devices, training configuration, final validation NLL and source metrics SHA-256. All 16 archived metrics files were rehashed against their run manifests for this release. This evidence covers short-run repeatability on distinct GPUs of the same model. The N2 50M-token study has its own protocol.

## N2 fidelity and activation-checkpoint benchmarks

### 1. Finite-precision reconstruction

The Phase N screen compared four strategies across 36 historical checkpoints and eight validation offsets per checkpoint. N2 passed the registered direct-fidelity gates for 36/36 checkpoints. The uncorrected inverse path passed 24/36.

The 1,152 checkpoint/offset/strategy records are repeated comparisons, not 1,152 independent training seeds.

### 2. Short matched training

The Phase D continuation used a 1.346B-parameter model, about 50M tokens, and four paired seeds.

- Mean N2-minus-exact validation-loss difference: **-0.003759**
- Internal engineering tolerance: **passed**
- Statistical non-inferiority at a +0.005 margin: **not established with four seeds**
- Later matched-window throughput ratio for N2 versus the N1 reference path: about **0.842**

The 43.2% memory figure belongs to this archived comparison against the saved-activation exact reference path. It must not be described as a 43.2% reduction versus full checkpointing.

### 3. Does N2 beat full activation checkpointing on A800?

The A800 resource probe compared N2 with full exact checkpointing using eager PyTorch Flash SDPA.

At sequence length 4096:

| Backend | Tokens/s | Peak allocated memory |
|---|---:|---:|
| Full checkpoint | 12,102.8 | 11,795,025,408 bytes |
| N2 | 8,672.1 | 11,834,347,520 bytes |

That is approximately **0.717× throughput** and **1.003× allocated memory** for N2 relative to full checkpointing. This was a short resource probe, not a long training run, but it is enough to rule out a blanket claim that the current N2 implementation is the faster or smaller default.

## Later exploratory series

The later C4/C8/Liger, cross-backend, structured-task, and long-horizon records are useful for follow-up work. They use different fixed-scale recipes, workloads, devices, or single-seed protocols. They should remain labeled as exploratory appendices rather than being added to the N2 seed count.

The public package does not include historical checkpoints, private data, credentials, or a complete GPU reproduction environment. A new result should report the model, device, PyTorch/CUDA versions, dtype, sequence length, batch, backend, peak allocated and reserved memory, tokens/s, and quality metric.

## What a useful contribution looks like

A reproducible comparison against `exact`, `checkpoint`, or `n2` is more useful than a bare speed claim. Please include:

1. the command or runner configuration;
2. the hardware and software versions;
3. the sequence length, batch, seed, and number of updates;
4. peak allocated/reserved memory and tokens/s;
5. the quality or gradient-fidelity metric;
6. whether the result is a fresh run or a historical artifact.

Open an issue for a reproducible correction or a clearly scoped new comparison.
