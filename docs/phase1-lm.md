# HF-Net and trust-region solver: offline ablation (2026-11-26)

Base: `2057235` (`exp/basalt-frontend-marg`). No online calibration, inverse-depth, FEJ, or DT
weighting changes. `--edge-mode adaptive` throughout. Initialization frames are not counted as lost.
The ONNX model SHA-256 was `354a23f9c28b75ea9056a8eb5586e3b13191426521fd3f5556e5bfd670fc39b5`;
CPU ORT 1.23.2, 320 × 200 input. CPU timing is mean synchronous `PushStereo` time, not a real-time
guarantee. Replays used two logical cores per process with multiple sequences running concurrently.

## Phase 1: hybrid recovery and loop closure, original backend

Both columns use `--enable-hybrid --enable-loop`. Map ATE is rigid SE(3)-aligned RMSE on optimized
keyframes; odometry ATE is on the high-rate trajectory. Compare like trajectories across models.
Loop counts come from the drained graph, not the final camera callback.

| Sequence | Features | Recovered tracks | Accepted loops | Odom ATE (m) | Map ATE (m) | ms/frame |
|---|---|---:|---:|---:|---:|---:|
| V1_03_difficult | ORB | 566 | 1 | 0.0798 | 0.0874 | 19.81 |
| V1_03_difficult | HF-Net | 598 | 45 | 0.0933 | 0.0580 | 26.64 |
| MH_03_medium | ORB | 11 | 25 | 0.1196 | 0.0684 | 15.00 |
| MH_03_medium | HF-Net | 11 | 92 | 0.1277 | 0.0534 | 17.58 |

All four runs had zero lost frames. HF-Net improved the optimized maps but not the raw odometry.
Descriptor-only track reattachment caused two speed spikes on TRON; verifying the actual inherited
KLT patch in both directions removed both. At dark frame 3468 (zero-based; mean left image intensity
14.6/255), one track passed recovery. No dataset-specific thresholds are used by the estimator.

## Phase 2.1: solver only, no hybrid or loops

| EuRoC sequence | Default GN ATE (m) | LM ATE (m) | Target (m) |
|---|---:|---:|---:|
| V1_01_easy | 0.0491 | 0.0486 | 0.048 |
| V1_02_medium | 0.0833 | 0.0813 | 0.060 |
| V1_03_difficult | 0.0910 | 0.0917 | 0.070 |
| MH_03_medium | 0.1233 | 0.1275 | 0.080 |

Zero lost frames in all eight EuRoC runs. The four default EuRoC trajectories and default TRON
trajectory were byte-identical before and after adding the opt-in solver. Absolute damping and
the causal translation anchor are retained; gated visual costs saturate at the gate instead of
disappearing from the trial objective. LM did not meet the promotion targets.

| TRON (4400 frames; loop off) | Recovered | med Δspeed | p95 Δspeed | max Δspeed | >1.5 m/s | End Z (m) |
|---|---:|---:|---:|---:|---:|---:|
| Default GN | 0 | 0.0212 | 0.1617 | 1.3154 | 0 | −11.664 |
| GN + HF-Net hybrid | 2259 | 0.0217 | 0.1596 | 0.4580 | 0 | −12.265 |
| LM only | 0 | 0.0214 | 0.1605 | 1.3482 | 0 | −10.602 |

Each TRON run published 4372 valid poses, with 15 initialization frames and 13 rejected outputs.
`scripts/eval_motion.py` computes Δspeed in m/s from published TUM positions without interpolating
missing outputs; it reproduces the cited baseline median and p95. No variant met the 5 m height target.
The native-resolution visual overlay uses the specified JPEG, common lower endpoint B, and fixed
4.275 px/m scale with one common launch heading from the baseline. No per-trajectory scale fitting.
The visual overlay is not a BLUE GAP pass: the exact line-fitting protocol for the supplied 17.26 m
reference was not independently reproduced. Keep LM opt-in. Do not attribute these results to FEJ
or inverse-depth landmarks.
