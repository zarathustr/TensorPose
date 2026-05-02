#pragma once

#include <vector>
#include <eigen3/Eigen/Dense>

struct TensorTT4DoFOptions {
    bool enable;
    int window_size;
    double relative_svd_tol;
    int max_rank1;
    int max_rank2;
    double prior_weight;
    double loop_blend_weight;
    double max_loop_translation_error;
    double max_loop_yaw_error_deg;

    TensorTT4DoFOptions()
        : enable(false),
          window_size(7),
          relative_svd_tol(1e-4),
          max_rank1(8),
          max_rank2(8),
          prior_weight(1.0),
          loop_blend_weight(0.6),
          max_loop_translation_error(5.0),
          max_loop_yaw_error_deg(20.0) {}
};

struct FourDoFPoseState {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d t;
    double yaw;
    double pitch;
    double roll;

    FourDoFPoseState()
        : t(Eigen::Vector3d::Zero()), yaw(0.0), pitch(0.0), roll(0.0) {}
};

typedef std::vector<FourDoFPoseState, Eigen::aligned_allocator<FourDoFPoseState> > FourDoFPoseVector;

FourDoFPoseVector TensorTTSmooth4DoFSequence(const FourDoFPoseVector& poses,
                                             const TensorTT4DoFOptions& options);

bool TensorTTRefineLoop4DoF(const FourDoFPoseVector& recent_poses,
                            const FourDoFPoseState& reference_pose,
                            Eigen::Matrix<double, 8, 1>& loop_info,
                            const TensorTT4DoFOptions& options,
                            double* consistency_score);
