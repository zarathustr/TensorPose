/* ----------------------------------------------------------------------------
 * Tensor-TT regularized pose-graph optimization extensions for DPGO.
 * -------------------------------------------------------------------------- */

#ifndef DPGO_INCLUDE_DPGO_TENSORTTPGO_H_
#define DPGO_INCLUDE_DPGO_TENSORTTPGO_H_

#include <DPGO/DPGO_solver.h>
#include <DPGO/manifold/Poses.h>

#include <string>
#include <vector>

namespace DPGO {

struct TensorTTParameters {
  size_t window_size;
  size_t max_rank1;
  size_t max_rank2;
  double svd_relative_tolerance;
  size_t outer_iterations;
  double prior_kappa;
  double prior_tau;
  bool verbose;

  TensorTTParameters()
      : window_size(7),
        max_rank1(8),
        max_rank2(8),
        svd_relative_tolerance(1e-4),
        outer_iterations(2),
        prior_kappa(200.0),
        prior_tau(20.0),
        verbose(false) {}
};

struct TrajectoryErrorStats {
  double mean_rotation_error_deg;
  double median_rotation_error_deg;
  double max_rotation_error_deg;
  double mean_translation_error;
  double median_translation_error;
  double max_translation_error;

  TrajectoryErrorStats()
      : mean_rotation_error_deg(0.0),
        median_rotation_error_deg(0.0),
        max_rotation_error_deg(0.0),
        mean_translation_error(0.0),
        median_translation_error(0.0),
        max_translation_error(0.0) {}
};

PoseArray alignPoseArrayToFirstPose(const PoseArray& poses);

TrajectoryErrorStats evaluateTrajectoryEstimate(const PoseArray& estimate,
                                                const PoseArray& ground_truth);

double computePoseGraphObjective(const std::vector<RelativeSEMeasurement>& measurements,
                                 const PoseArray& poses);

PoseArray tensorTTSmoothPoses(const PoseArray& poses,
                              const TensorTTParameters& params);

PoseArray solveTensorTTPGO(const std::vector<RelativeSEMeasurement>& measurements,
                           const ROptParameters& opt_params,
                           const TensorTTParameters& tt_params,
                           const PoseArray* T0 = nullptr);

void writePoseArrayToCsv(const PoseArray& poses, const std::string& filename);

}  // namespace DPGO

#endif  // DPGO_INCLUDE_DPGO_TENSORTTPGO_H_
