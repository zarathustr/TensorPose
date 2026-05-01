# TensorPose: Tensor-Manifold Pose Representation

## Authors
Jin Wu, Haoang Li, Xiangcheng Hu, Han Zang, Xi Li, Jiwen Lu, and Wei He

University of Science and Technology Beijing, China

## Introduction
This repository contains the project code for **TensorTT**, the tensor-manifold pose representation described in the accompanying paper **Tensor-Manifold Pose Representation**. The project studies a unified geometric back-end model for pose estimation tasks including structure from motion (SfM), LiDAR odometry, rotation averaging, and pose graph optimization (PGO).

The core idea is to convert an active window of poses into anchor-relative local coordinates, organize those coordinates as a structured pose tensor, and constrain the tensor to a fixed-rank tensor-train manifold. The tensor-train chart provides compact computation while preserving temporal, graph, and sensor-channel coupling. TensorTT is therefore used as a structured manifold prior around standard Lie-group geometric factors rather than as a replacement for reprojection, relative-pose, or relative-rotation residuals.

This repository packages three TensorTT implementation branches:

- `colmap-TensorTT`: TensorTT sparse pose regularization and comparison tooling inside a COLMAP-based SfM pipeline.
- `dpgo-TensorTT`: TensorTT regularized single-robot pose graph optimization on top of the DPGO codebase.
- `VINS-Mono-TensorTT`: TensorTT loop-closure refinement and 4-DoF pose graph priors inside VINS-Mono.

The LaTeX-referenced paper figures have been copied into `figures/` so the repository README can be read together with the manuscript visual material.

## Theory Overview

<p align="center">
  <img src="figures/tensorTT.png" width="82%" alt="Overview of TensorTT pose representation" />
</p>

TensorTT starts from an active pose set in a sliding window or local subgraph. After selecting an anchor pose, each state is mapped into an anchor-relative coordinate chart. For a pose group such as `SO(3)`, `SE(3)`, or `Sim(3)`, this removes the dominant global gauge and yields local coordinates that can be organized by time or graph order, sensing/channel index, and pose coordinate.

In abstract form, the geometric back-end still keeps the usual least-squares structure

$$
\min_{\mathcal X_t} \sum_i \|r_i(\mathcal X_t)\|^2,
$$

but TensorTT adds a fixed-rank tensor-manifold representation for the local pose coordinates. If the active window contains anchor-relative coordinates \(x_{k,s}\), the pose tensor is arranged as

$$
\mathcal P_t(k,s,c) = [x_{k,s}]_c.
$$

This tensor is constrained to a tensor-train manifold

$$
\mathcal P_t \in \mathcal M_{\mathbf r}^{TT},
$$

where the rank vector controls the amount of cross-pose coupling. Low ranks enforce coherent trajectory structure, while larger ranks recover a more flexible local model.

## Tensorization And Optimization

<p align="center">
  <img src="figures/tensors.png" width="48%" alt="Anchor-relative pose tensor construction" />
  <img src="figures/optimization.png" width="48%" alt="Tensor manifold optimization pipeline" />
</p>

The implementation follows the paper's product-manifold viewpoint. Pose variables remain on Lie groups, while the anchor-relative tensor lives on a fixed-rank tensor-train manifold. Local optimization alternates between geometric residual evaluation and tensor-train retraction or smoothing. In the code, the practical TensorTT step is expressed as:

1. collect recent or globally ordered poses;
2. convert them into anchor-relative local coordinates;
3. build a dense third-order pose tensor;
4. apply TT-SVD / TT rounding with explicit rank and relative tolerance controls;
5. map the reconstructed tensor coordinates back to pose variables;
6. optionally refine the geometric objective from the TensorTT-smoothed initialization or add TensorTT priors.

The paper also discusses global strategies through certifiable semidefinite initialization for windowed rotations and homotopy continuation toward the full tensor-manifold objective. The repository focuses on practical C++ integrations of the tensor representation inside existing SfM, PGO, and visual-inertial pose-graph pipelines.

## From Paper To Code

<p align="center">
  <img src="figures/summary_rot_err.jpg" width="48%" alt="Cross-scenario TensorTT rotation error summary" />
  <img src="figures/summary_trans_err.jpg" width="48%" alt="Cross-scenario TensorTT translation error summary" />
</p>

The paper evaluates TensorTT across multiple pose-estimation regimes. The codebase mirrors those regimes through three independent branches:

| Directory | Problem family | TensorTT entry points |
| --- | --- | --- |
| `colmap-TensorTT` | Complete-trajectory and sliding-window SfM | `automatic_reconstructor --tensor_tt 1`, `automatic_reconstructor_compare` |
| `dpgo-TensorTT` | Pose graph optimization and synthetic noise sweeps | `tensor-tt-single-robot-example`, `tensor-tt-noise-sweep` |
| `VINS-Mono-TensorTT` | Visual-inertial loop closure and 4-DoF PGO | `tensor_tt_enable` YAML fields and TensorTT pose-graph priors |

The common data flow is the same in all three branches: standard geometric estimation first creates or updates a pose trajectory, TensorTT builds a low-rank anchor-relative representation, and the resulting smoothed poses or priors are fed back into the estimator.

## COLMAP TensorTT Branch

`colmap-TensorTT` extends COLMAP with TensorTT pose regularization after sparse mapping. The implementation adds a TensorTT option to the automatic reconstruction path and a comparison command that runs original COLMAP and TensorTT-regularized reconstruction on the same image set.

Important files:

- `colmap-TensorTT/src/colmap/controllers/tensor_tt_pose_regularizer.h`
- `colmap-TensorTT/src/colmap/controllers/tensor_tt_pose_regularizer.cc`
- `colmap-TensorTT/src/colmap/ui/automatic_reconstruction_widget.cc`
- `colmap-TensorTT/doc/tensor_tt_integration.md`
- `colmap-TensorTT/scripts/matlab/plot_tensor_tt_colmap_compare.m`

Build from the COLMAP tree:

```bash
cd colmap-TensorTT
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Run automatic reconstruction with TensorTT:

```bash
colmap automatic_reconstructor \
  --workspace_path /path/to/workspace \
  --image_path /path/to/images \
  --tensor_tt 1 \
  --tensor_tt_window_size 7 \
  --tensor_tt_relative_svd_tol 1e-4 \
  --tensor_tt_max_rank1 8 \
  --tensor_tt_max_rank2 8 \
  --tensor_tt_refine_with_global_ba 1
```

Run original-vs-TensorTT comparison:

```bash
colmap automatic_reconstructor_compare \
  --workspace_path /path/to/workspace \
  --image_path /path/to/images \
  --comparison_output_path /path/to/workspace/tensor_tt_compare \
  --comparison_reuse_preprocessing 1 \
  --tensor_tt_window_size 7 \
  --tensor_tt_relative_svd_tol 1e-4 \
  --tensor_tt_max_rank1 8 \
  --tensor_tt_max_rank2 8
```

The comparison command writes summary CSV files and trajectory CSV files that can be plotted with `plot_tensor_tt_colmap_compare.m`.

## DPGO TensorTT Branch

`dpgo-TensorTT` extends Distributed Pose Graph Optimization with a TensorTT regularized single-robot solver. It first solves the standard PGO problem, tensorizes the trajectory in an anchor-relative frame, applies windowed TT-SVD smoothing, and then re-solves with TensorTT-induced pose priors.

Important files:

- `dpgo-TensorTT/include/DPGO/TensorTTPGO.h`
- `dpgo-TensorTT/src/TensorTTPGO.cpp`
- `dpgo-TensorTT/examples/TensorTTSingleRobotExample.cpp`
- `dpgo-TensorTT/examples/TensorTTNoiseSweepBenchmark.cpp`
- `dpgo-TensorTT/matlab/plot_tensor_tt_dpgo_noise_sweep.m`
- `dpgo-TensorTT/matlab/plot_tensor_tt_dpgo_dataset_compare.m`

Install the base dependencies on Ubuntu:

```bash
sudo apt-get install build-essential cmake-gui libsuitesparse-dev \
  libboost-all-dev libeigen3-dev libgoogle-glog-dev
```

Build:

```bash
cd dpgo-TensorTT
mkdir build
cd build
cmake ../
make
```

Run a single dataset comparison:

```bash
./bin/tensor-tt-single-robot-example ../data/grid3D.g2o ../build/tensor_tt_example
```

Run the synthetic noise sweep:

```bash
./bin/tensor-tt-noise-sweep ../build/tensor_tt_dpgo_noise_sweep.csv 20 40 0.02,0.05,0.1,0.2
```

The sweep evaluates `LOOP_2D`, `LOOP_3D`, and `SPARSE_3D` scenarios and compares `DPGO_Original` against `DPGO_TensorTT`.

## VINS-Mono TensorTT Branch

`VINS-Mono-TensorTT` adds TensorTT support to the VINS-Mono pose graph and loop-closure backend. Conventional mode keeps the original VINS-Mono loop closure and 4-DoF pose graph. TensorTT mode refines accepted loop constraints using a recent sliding window of anchor-relative poses and adds TensorTT priors to the 4-DoF optimization.

Important files:

- `VINS-Mono-TensorTT/pose_graph/README_tensor_tt.md`
- `VINS-Mono-TensorTT/pose_graph/src/utility/TensorTT4DoF.h`
- `VINS-Mono-TensorTT/pose_graph/src/utility/TensorTT4DoF.cpp`
- `VINS-Mono-TensorTT/pose_graph/src/pose_graph.cpp`
- `VINS-Mono-TensorTT/pose_graph/matlab/compare_vins_tensor_tt_pose_graph.m`

TensorTT YAML fields:

```yaml
tensor_tt_enable: 1
tensor_tt_window_size: 7
tensor_tt_max_rank1: 8
tensor_tt_max_rank2: 8
tensor_tt_relative_svd_tol: 1.0e-4
tensor_tt_prior_weight: 1.0
tensor_tt_loop_blend_weight: 0.6
tensor_tt_max_loop_translation_error: 5.0
tensor_tt_max_loop_yaw_error_deg: 20.0
```

Build in a ROS catkin workspace:

```bash
cd ~/catkin_ws/src
ln -s /path/to/TensorPose/VINS-Mono-TensorTT VINS-Mono-TensorTT
cd ..
catkin_make
source devel/setup.bash
```

Run the EuRoC example:

```bash
roslaunch vins_estimator euroc.launch
roslaunch vins_estimator vins_rviz.launch
rosbag play /path/to/MH_01_easy.bag
```

Enable TensorTT by adding the YAML fields above to the active VINS configuration file.

## Experimental Figures

<p align="center">
  <img src="figures/sliding_window_sfm_rot_err.jpg" width="48%" alt="Sliding-window SfM rotation errors" />
  <img src="figures/sliding_window_sfm_trans_err.jpg" width="48%" alt="Sliding-window SfM translation errors" />
</p>

<p align="center">
  <img src="figures/pgo_rot_err.jpg" width="32%" alt="PGO rotation errors" />
  <img src="figures/pgo_trans_err.jpg" width="32%" alt="PGO translation errors" />
  <img src="figures/rot_avg_err.jpg" width="32%" alt="Rotation averaging errors" />
</p>

<p align="center">
  <img src="figures/sfm.png" width="48%" alt="South Building TensorTT SfM reconstruction" />
  <img src="figures/euroc.png" width="48%" alt="EuRoC TensorTT pose graph result" />
</p>

The copied `figures/` folder contains all image assets referenced by `tip_tensor_manifold.tex`:

- `tensorTT.png`, `tensors.png`, `optimization.png`, `uncertainty.png`
- `lidar_odom_rot_err.jpg`, `lidar_odom_trans_err.jpg`
- `sliding_window_sfm_rot_err.jpg`, `sliding_window_sfm_trans_err.jpg`
- `pgo_rot_err.jpg`, `pgo_trans_err.jpg`, `rot_avg_err.jpg`
- `summary_rot_err.jpg`, `summary_trans_err.jpg`
- `complete_trj_sfm_runtime.jpg`
- `cov_slsfm.jpg`, `cov_rot_averaging.jpg`
- `sfm.png`, `euroc.png`

## Configuration Notes

Across the three branches, the most important TensorTT controls are:

| Option | Meaning |
| --- | --- |
| `window_size` / `tensor_tt_window_size` | Number of recent or ordered poses used to build each local tensor |
| `max_rank1`, `max_rank2` | Maximum tensor-train ranks for the two unfoldings of the third-order pose tensor |
| `relative_svd_tol` / `tensor_tt_relative_svd_tol` | Singular-value threshold used during TT-SVD rank selection |
| `prior_weight` / `tensor_tt_prior_weight` | Strength of TensorTT pose priors in optimization branches that add residuals |
| `loop_blend_weight` | Blend weight used when refining loop constraints in VINS-Mono |

Smaller ranks and stricter tolerances enforce stronger trajectory coherence. Larger ranks keep more local variation and make TensorTT behave closer to the original estimator.

## References

1. **Wu, J.**, Li, H., Hu, X., Zang, H., Li, X., Lu, J., and He, W. **Tensor-Manifold Pose Representation**. Manuscript for IEEE Transactions on Image Processing.
2. **Schonberger, J. L.**, and Frahm, J. M. **Structure-from-Motion Revisited**. CVPR, 2016.
3. **Tian, Y.**, Khosoussi, K., Rosen, D. M., and How, J. P. **Distributed Certifiably Correct Pose-Graph Optimization**. IEEE Transactions on Robotics, 2021.
4. **Qin, T.**, Li, P., and Shen, S. **VINS-Mono: A Robust and Versatile Monocular Visual-Inertial State Estimator**. IEEE Transactions on Robotics, 2018.

## License

This repository integrates several research codebases with their own upstream licenses. Please check the license files inside each branch before redistributing or using the code commercially.
