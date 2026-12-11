# Phase 2/3: EuRoC ablations

The backend-only ablations use one checked-in YAML and adaptive edges on all four sequences.
Hybrid recovery and loop closure are enabled in the joint HF-Net replay below.
ATE is rigidly aligned odometry RMSE, not the error of a loop-optimized map. Lost counts
exclude initialization. TRON is a TUM export only; it is not used to select parameters.

- Depth: anchored left bearing plus scalar inverse depth, relative host and target pose
  Jacobians, bounded LM back-substitution, rehost to the earliest remaining observer.
- FEJ: live and marginal factors share the hosted projection. Residuals are current;
  Jacobians use frozen states. The marginal prior projects out translation and yaw
  before square-root compression. Gauge shifts translate frozen positions as well.
  A matrix-scale roundoff floor applies to covariance extraction only, not to LM damping.
- DT: FEJ plus anisotropic edge whitening in the mixed-frame body residual. The test
  checks the full covariance transport by finite differences with nonidentity extrinsics.
- All: DT plus a shared timing correction with a 20 ms prior, stereo pixel velocities,
  LM rollback and retained time cross terms in marginalization. A synthetic test injects
  +10 ms and −10 ms separately (3 ms tolerance). It does not validate a hardware clock.

Reproduce with `python3 scripts/ablate_backend.py OUTPUT --save-tron`. Times in the logs
are concurrent CPU replay times, not isolated real-time latency measurements.
The original default light-switch test retains its 0.8° attitude requirement. A separate
run with Hessian weighting measured 0.813° on that synthetic sequence: correct covariance
transport does not imply uniformly better tracking. The new switches remain opt-in.

## Results before the MH_03 investigation (ATE RMSE, metres)

| Backend | V1_01 easy | V1_02 medium | V1_03 difficult | MH_03 medium |
|---|---:|---:|---:|---:|
| Baseline | 0.0491 | 0.0833 | 0.0916 | 0.1233 |
| LM | 0.0486 | 0.0813 | 0.0894 | 0.1275 |
| LM + depth | 0.0568 | 0.0694 | 0.0746 | 0.1878 |
| + FEJ | 0.0675 | 0.0840 | 0.0764 | 0.1937 |
| + DT | 0.0741 | 0.0849 | 0.0777 | 0.1937 |
| + time correction | 0.1048 | 0.0724 | 0.1138 | 0.3225 |
| Acceptance target | 0.048 | 0.060 | 0.070 | 0.080 |

All 24 runs completed with zero post-initialization losses. These are cumulative ablations;
in particular the last row of measurements does not measure the effect of time correction on
the legacy solver. Depth improved V1_02 and V1_03 over baseline but degraded MH_03. Final
timing corrections (in sequence order) were −0.462, −0.155, −0.116 and −0.197 ms.
These small estimates do not by themselves demonstrate timing observability. No configuration
passed all targets. Keep the original defaults; the MH_03 regression is a blocker to promotion.
The baseline V1_03 value is from this replay, not copied from the earlier report.

## Phase 2 investigation on MH_03

The original hosted path changed both triangulation and marginalization. It allowed
the oldest frame's active tracks to bypass the marginal prior whenever two camera views
remained. That discarded their measurements on the departing frame. It also replaced
the triangulated direction with a single left pixel. Subsequent scalar depth updates
could move the landmark only along that ray.

| MH_03 control, starting from the original hosted solver | ATE RMSE (m) |
|---|---:|
| Original hosted solver | 0.1878 |
| Restore XYZ triangulation limits only | 0.1877 |
| Preserve the triangulated initial direction only | 0.1672 |
| Restore the oldest-frame marginalization policy only | 0.1334 |
| Restore that policy and preserve the triangulated direction | 0.1131 |

The last control gave 0.0821 m on V1_02, compared with 0.0813 m for XYZ LM.
The revised initialization therefore estimates the two host bearing coordinates from
the available stereo and temporal reprojections at the triangulated depth. It takes
one Huber-weighted angular step during initialization. The window optimizer still
eliminates one scalar per landmark. Oldest-frame removal absorbs the track into the
prior once. Interior removal can keep a supported track active and transfer its host.

### Matched Phase 2 replay

| Backend | V1_01 easy | V1_02 medium | V1_03 difficult | MH_03 medium |
|---|---:|---:|---:|---:|
| XYZ + LM | 0.0486 | 0.0813 | 0.0894 | 0.1275 |
| Revised hosted depth + LM | 0.0538 | 0.0737 | 0.0683 | 0.1183 |
| Full Phase 2, including FEJ | 0.0529 | 0.0585 | 0.0695 | 0.1327 |
| Acceptance target | 0.0480 | 0.0600 | 0.0700 | 0.0800 |

Each entry is rigid SE(3)-aligned ATE RMSE in metres. All modes use the same
seven-keyframe configuration and adaptive edges. All 12 runs completed with zero
post-initialization losses. Reproduce with
`python3 scripts/ablate_backend.py OUTPUT --modes lm depth fej --save-tron`.
TRON uses the last mode for its trajectory export.

The FEJ solver chooses the previous keyframe's translation and heading as its
coordinate reference for the LM step. The published covariance is conditional on
that same choice. The marginal prior retains its four-dimensional gauge nullspace.
With the revised landmarks, selecting this reference reduced one-second attitude
RPE on MH_03 from 2.138° to 0.288° RMS over the same 2,611 pose pairs. The synthetic
sliding-window test rotates the initial world frame by 0.7 rad and checks the
transformed trajectories and the validity of both pose covariances.

V1_02 and V1_03 meet their targets with full Phase 2. On MH_03 the inverse-depth
change recovers 69.5 mm against its previous implementation and improves on XYZ LM
by 9.2 mm. Adding FEJ gives back 14.4 mm. MH_03 and V1_01 remain above the full
phase targets, so the experimental solver stays opt-in.

## Joint HF-Net, Phase 2 and Phase 3 replay

The four sequences share `config/euroc_stereo_imu.yaml`, a seven-keyframe window and
adaptive edge alignment. The joint runs enable hybrid recovery and asynchronous NetVLAD
retrieval with the published 320 × 200 HF-Net model on CPU ONNX Runtime. The model SHA-256
is `354a23f9c28b75ea9056a8eb5586e3b13191426521fd3f5556e5bfd670fc39b5`.
The ablation harness checks the loaded backend and its actual inference counters.
Use the joint replay command in the README. For the P2 control, omit the model and use
`--modes fej`.

### Trajectory accuracy

ATE is rigid SE(3)-aligned RMSE in metres. The odometry columns score the same camera
timestamps across phases. Map columns score the optimized graph at its keyframe timestamps.

| Sequence | XYZ + LM odom | P2 odom | P1+P2 odom | P1+P2 map | P1+P2+P3 odom | P1+P2+P3 map | Pure VIO target |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1_01 | 0.0486 | 0.0529 | 0.0542 | 0.0453 | 0.0514 | 0.0462 | 0.0480 |
| V1_02 | 0.0813 | 0.0585 | 0.0623 | 0.0333 | 0.0624 | 0.0339 | 0.0600 |
| V1_03 | 0.0894 | 0.0695 | 0.0784 | 0.0553 | 0.0895 | 0.0545 | 0.0700 |
| MH_03 | 0.1275 | 0.1327 | 0.1386 | 0.0591 | 0.1214 | 0.0508 | 0.0800 |

Adding P1 to P2 retains 19.0 mm and 11.0 mm of improvement over XYZ LM on V1_02 and
V1_03 respectively. Relative to P2 alone it gives back 3.8 mm and 8.9 mm, and adds
5.9 mm of error on MH_03. At the exact same MH_03 keyframe timestamps, P1+P2 raw odometry
scores 0.1243 m and the optimized map scores 0.0591 m.

With Hessian edge weighting active and online timing disabled, odometry ATE is 0.0542,
0.0608, 0.0774 and 0.1386 m in table order. Enabling online timing increases the V1_03
error by 12.1 mm and reduces the MH_03 error by 17.2 mm in this matched comparison.
Full P3 improves MH_03 odometry by 11.3 mm relative to P2 alone. V1_03 returns to the
XYZ LM error within 0.1 mm. A separate four-sequence run with loop closure disabled and
hybrid recovery enabled reproduces all four full-stack camera odometry trajectories
byte for byte. All four exceed the pure VIO acceptance targets. Initialization completed
without subsequent tracking loss on all four sequences in each configuration.

| Sequence | P1+P2 inferences / recovered tracks / loops | Full-stack inferences / recovered tracks / loops | Full-stack final timing correction (ms) |
|---|---:|---:|---:|
| V1_01 | 262 / 3 / 115 | 262 / 3 / 116 | −0.733 |
| V1_02 | 213 / 82 / 53 | 217 / 85 / 53 | +0.395 |
| V1_03 | 699 / 605 / 45 | 703 / 620 / 45 | −0.101 |
| MH_03 | 227 / 11 / 87 | 228 / 11 / 85 | −0.140 |

### Timing, edge weighting and high-rate output

The DT aligner relinearizes at the accepted finest-level pose. The edge factor scales
its inverse Hessian with the residual variance, transports it to the body residual
coordinates and adds the noise floor before whitening.

The configured nominal camera–IMU offset converts IMU samples to the camera clock at ingestion.
The window estimates one additional scalar using visual pixel velocities. The solver tracks
which eye has a measured velocity. The next observed displacement supplies the missing forward
slope at a track's first endpoint. The inverse-depth host carries the timing derivative through
rehosting. PnP seeding, triangulation, and landmark pruning use the corresponding observation
time. A fixed 20 ms prior and the retained marginal cross terms constrain the online estimate.

In the accelerating synthetic stereo–IMU test, both signs of a 10 ms exposure delay are
recovered within 3 ms. A separate V1_03 sensitivity run changes only the nominal alignment by
+10 ms and −10 ms. The estimator returns +9.23 ms and −9.50 ms respectively. All benchmark
rows above use the original zero nominal offset. The joint light-switch test checks 5 cm
position and 0.8° attitude bounds with online timing and Hessian weighting active.

The optional 100 Hz output uses each guarded stereo pose as the starting point for bias-corrected
IMU propagation. Independent synthetic checks query between IMU samples, compare two equivalent
clock domains, and exercise reset and missing-data handling. The dense replay measures output
cadence on dataset time. The four public sequences yielded 14,206, 8,495, 10,691 and 13,445
poses respectively with continuous 10 ms spacing. The 100 Hz and camera-rate ATE values agree
to four decimal places on each sequence. On-device scheduling latency requires separate
hardware measurements.

## Online clock ablation after stationary initialization

The first moving image of V1_03 arrives at frame 138 (6.90 s). The stationary
update had advanced the initial state's IMU cursor to 6.85 s while retaining
the stereo pixels and inverse-depth hosts from the 0.50 s bootstrap exposure.
The joint fit produced a −61.35 ms clock step on a 50 ms frame interval.
The final correction of −0.10 ms concealed the transient. Replacing only the
pixels left a −62.34 ms step. Replacing the stereo pixels and retriangulating
their hosts together reduced the step to −4.79 ms in isolation.

The smoother records visual exposure time separately from the IMU cursor. On
departure from the initial stationary hold it rebuilds the single unconstrained
visual anchor from the last stationary stereo pair. The inertial state keeps
its original FEJ point while ZARU refines its live bias. The last stationary
image retains its measured optical flow as the vehicle starts to move. Later
stops preserve existing hosts and marginalized information. Each new host lifts
its own pixel velocity into the bearing chart.

KLT measures displacement over an interval. With IMU data, the frontend uses
the difference between endpoint and interval-average angular velocity to
correct the rotational part of that measurement. The stereo constraint couples
the two eyes' rates perpendicular to the epipolar line while preserving the
right-eye disparity rate along it. In the finite-difference path, the frontend
records the predecessor exposure, allowing an unfrozen interior observation
to combine adjacent slopes using their actual durations.

The stationary-anchor regression feeds two different bootstrap stereo histories
into the same last stationary exposure and outgoing IMU and stereo stream.
Before the fix the estimated clock offsets differed by 183.09 ms. The test
requires the difference to remain below 10 ns and the pose difference below
1e-7 in the local SE(3) coordinates. The accelerating stereo test exercises
positive and negative exposure offsets and verifies that a held correction stays
exactly zero at every update.

Use the same ORT-enabled build for all three commands. The first run exercises
P2 alone. The second holds the residual clock correction at zero after landmark
Schur elimination, with identical timing-aware geometry, FEJ and DT factors.
The third lets LM estimate the residual offset. The EuRoC configuration and
published model are shared across sequences. TRON is exported only in the last
run.

```sh
python3 scripts/ablate_backend.py "$OUT/p2" --runner "$RUNNER" --modes fej
python3 scripts/ablate_backend.py "$OUT/fixed" --runner "$RUNNER" --hfnet-model "$MODEL" --modes td0
python3 scripts/ablate_backend.py "$OUT/full" --runner "$RUNNER" --hfnet-model "$MODEL" --modes all --save-100hz --save-tron
```

At frame 138 the revised clock correction was −6.73 ms. Replaying V1_03
with the nominal offset shifted by ±10 ms gave final corrections of +9.68 ms
and −9.08 ms. The negative-offset replay briefly reached −40.26 ms on frame
137. These offset-injection runs measure sensitivity and are excluded from the
trajectory comparison. The four benchmark runs all use the original calibration.
A second nominal online replay with diagnostics returned 0.0792 m odometry ATE.

The table uses identical CPU affinity per sequence for each mode. The first
four numeric columns score camera-rate odometry against EuRoC ground truth
with rigid SE(3) alignment, in metres. The last column scores only optimized
map keyframes. Full-stage runs recorded 262, 217, 694 and 228 successful
HF-Net inferences respectively with zero failures or post-initialization losses.

| Sequence | P2 | Previous full | Revised full, fixed clock | Revised full, online clock | Revised map |
|---|---:|---:|---:|---:|---:|
| V1_01 | 0.0529 | 0.0514 | 0.0539 | 0.0533 | 0.0463 |
| V1_02 | 0.0585 | 0.0624 | 0.0740 | 0.0648 | 0.0332 |
| V1_03 | 0.0695 | 0.0895 | 0.0795 | 0.0787 | 0.0559 |
| MH_03 | 0.1327 | 0.1214 | 0.1353 | 0.1238 | 0.0508 |

On V1_03 the revised online fit recovers 10.8 mm against the previous full
pipeline. The matched online advantage over a fixed clock is 0.8 mm. Across
two runs per setting, online ATE ranged from 0.0787 to 0.0792 m, and fixed
ATE from 0.0795 to 0.0804 m. The earlier 0.0774 m DT-only run used different
startup geometry. P2 alone remains ahead on this sequence by 9.2 mm.

V1_02 retains 16.5 mm against XYZ + LM, while P2 alone is better by 6.3 mm.
MH_03 retains 8.9 mm against P2. V1_02 and MH_03 each give back 2.4 mm
of odometry accuracy relative to the previous full pipeline.
