# Tensor-TT Automatic Reconstruction Integration

This source tree adds two Tensor-TT related entry points to COLMAP.

The first entry point is an optional Tensor-TT sparse pose regularization stage
inside the existing automatic reconstruction pipeline. In the GUI Automatic
Reconstruction dialog, the Tensor-TT method can be enabled by checking
**Enable Tensor-TT method** in the section **Tensor-TT sparse pose
regularization**.

The second entry point is a dedicated command-line comparison mode that runs the
original automatic reconstruction pipeline and the Tensor-TT regularized
pipeline on the same image set, summarizes their sparse reconstruction metrics,
runtime, and trajectories, and exports MATLAB-ready CSV files.

## GUI option

The GUI option mock-up is stored at:

- `doc/tensor_tt_automatic_reconstruction_option.png`

The corresponding source file is:

- `src/colmap/ui/automatic_reconstruction_widget.cc`

## Automatic reconstruction with Tensor-TT

Example CLI usage:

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

The Tensor-TT method is applied after sparse mapping and before writing the
final sparse model. The method performs the following operations:

1. Collects the registered camera poses from the sparse model.
2. Orders the registered images and builds overlapping pose windows.
3. Tensorizes anchor-relative 6-DoF pose coordinates into a third-order tensor.
4. Applies tensor-train factorization and tensor-train rounding.
5. Writes back the smoothed poses to the sparse reconstruction.
6. Optionally runs a final global bundle adjustment from the Tensor-TT
   initialization.

## Original vs Tensor-TT comparison mode

Example CLI usage:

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

This command writes the following outputs under the comparison directory:

- `original/` for the original COLMAP reconstruction.
- `tensor_tt/` for the Tensor-TT regularized reconstruction.
- `tensor_tt_compare_summary.csv` with the comparison statistics.
- `original/trajectory_best.csv` and `tensor_tt/trajectory_best.csv` with the
  best sparse trajectory of each method.

The summary CSV reports the following metrics for the best sparse model of each
method:

- number of sparse models,
- registered images,
- 3D points,
- observations,
- mean track length,
- mean observations per registered image,
- mean reprojection error,
- shared preprocessing runtime,
- method-specific runtime,
- total runtime.

## MATLAB plotting

A MATLAB script is provided at:

- `scripts/matlab/plot_tensor_tt_colmap_compare.m`

Example MATLAB usage:

```matlab
plot_tensor_tt_colmap_compare('/path/to/workspace/tensor_tt_compare')
```

The script reads `tensor_tt_compare_summary.csv` and the exported trajectory CSV
files, and then writes the following figures into the comparison directory:

- `tensor_tt_compare_summary.png`
- `tensor_tt_compare_runtime.png`
- `tensor_tt_compare_trajectory.png`
- `tensor_tt_compare_tradeoff.png`

It also writes `tensor_tt_compare_relative_gain.csv` with the relative changes
from the original method to the Tensor-TT method.
