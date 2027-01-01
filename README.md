# SLAM_Object_QuadricSLAM

**PAI-SG Phase 11 `QuadricSLAM` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| QuadricSLAM | `state_spatial.mapping_slam` | non_learning | not_applicable | pass | 0.784 | 5 / 5 |

## Method

Objects are ellipsoids (dual quadrics); 2D boxes of a detector constrain cameras and ellipsoids together. Reference: the noisy odometry that the method receives; minimum 0.30.

Paper: Nicholson, Milford & Suenderhauf, QuadricSLAM: Dual quadrics from object detections as landmarks in object-oriented SLAM, IEEE RA-L 2019

### Step by step

```text
QuadricSLAM - dual quadrics from object detections as landmarks (Nicholson, Milford, Suenderhauf, IEEE RA-L 2019).

Idea: a landmark is not a point but an ellipsoid. In DUAL form (the set of its tangent planes) an ellipsoid is a 4x4 matrix Q*, and its
image in a camera P is the dual conic C* = P Q* P^T. The 2D box of a detector must touch the outline of that conic.
  1. Start value: every side of a 2D box, seen from its camera, is a plane that touches the object: plane^T Q* plane = 0. With three or more
     views this is a linear system for the 10 numbers of Q* (solved by SVD).
  2. Q* is written as centre, rotation and three radii, so that it always stays an ellipsoid.
  3. All camera poses and all ellipsoids are optimised together: odometry factors between cameras, box factors between cameras and objects.
Input here: noisy odometry and noisy 2D boxes with known object identity (simulated detector, some boxes missing).
```

Read `code/slam_quadricslam.py` from top to bottom: the functions follow these steps. `code/slam_core.py` holds the common tools (rotations, projection, bundle adjustment, simulated room); `code/slam_run.py` only computes the score.

## Results

Data: simulated objects, noisy odometry and noisy 2D boxes with known identity, some boxes missing.

Value: 1 - ATE / ATE of the reference; ATE = RMS position error after alignment.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cpu_sl_quadricslam` | 0.784 | 0.000 | 0.300 | - | pass |
| 778 | `cpu_sl_quadricslam_s778` | 0.867 | 0.000 | 0.300 | - | pass |
| 779 | `cpu_sl_quadricslam_s779` | 0.847 | 0.000 | 0.300 | - | pass |
| 780 | `cpu_sl_quadricslam_s780` | 0.873 | 0.000 | 0.300 | - | pass |
| 781 | `cpu_sl_quadricslam_s781` | 0.975 | 0.000 | 0.300 | - | pass |

All 5 finished seeds: mean 0.869, range 0.784 - 0.975 (failed runs included).

![true and estimated path, seed 777](trajectory.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| ate_m | 0.0264 |
| ate_reference_m | 0.1218 |
| reference | odometry |
| path_points | 60 |
| seconds_per_run | 8.9 |
| objects | 12 |
| box_observations | 654 |
| median_object_centre_error_m | 0.0263 |
| median_centre_error_at_start_m | 0.284 |
| peak_vram_gb | 0.0 |

</details>

This is a compact re-implementation written to UNDERSTAND the algorithm, not the official code. It was tested only on simulated data with known ground truth; nothing here says how the official system performs on real sequences, and the speed is that of a study file in Python. The code was written and debugged with the simulated seeds 777-779, so a pass on them shows that the implementation works; seeds 780 and 781 were not used during development. Left out or simplified: data association is given.

S rule: completed, finite output, the repeated run gives the same result, value >= minimum (fixed before the run). Nothing is trained.

## Weights

No weights are released: the algorithm has none.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python slam_run.py --model quadricslam --name cpu_sl_quadricslam
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
