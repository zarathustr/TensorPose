# Tensor-TT integration for VINS-Mono pose graph

This patch adds a Tensor-TT regularized alternative for the pose graph and loop-closure backend.

## New YAML fields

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

## Method

- Conventional mode keeps the original VINS-Mono loop closure and 4-DoF pose graph.
- Tensor-TT mode refines accepted loop constraints using a recent sliding window of anchor-relative poses and adds Tensor-TT priors to the 4-DoF pose graph optimization.

## MATLAB

Use `pose_graph/matlab/compare_vins_tensor_tt_pose_graph.m` to compare trajectories from two runs.
