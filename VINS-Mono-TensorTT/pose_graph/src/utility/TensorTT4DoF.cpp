#include "utility/TensorTT4DoF.h"
#include "utility/utility.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <eigen3/Eigen/SVD>

namespace {

class DenseTensor3 {
public:
    DenseTensor3() : n1_(0), n2_(0), n3_(0) {}
    DenseTensor3(size_t n1, size_t n2, size_t n3)
        : n1_(n1), n2_(n2), n3_(n3), data_(n1 * n2 * n3, 0.0) {}

    inline double& operator()(size_t i, size_t j, size_t k) {
        return data_[i * n2_ * n3_ + j * n3_ + k];
    }

    inline double operator()(size_t i, size_t j, size_t k) const {
        return data_[i * n2_ * n3_ + j * n3_ + k];
    }

    size_t dim1() const { return n1_; }
    size_t dim2() const { return n2_; }
    size_t dim3() const { return n3_; }

private:
    size_t n1_, n2_, n3_;
    std::vector<double> data_;
};

class TensorTrain3 {
public:
    TensorTrain3() : n1_(0), n2_(0), n3_(0), r1_(1), r2_(1) {}

    void factorize(const DenseTensor3& tensor, const TensorTT4DoFOptions& options) {
        n1_ = tensor.dim1();
        n2_ = tensor.dim2();
        n3_ = tensor.dim3();
        if (n1_ == 0 || n2_ == 0 || n3_ == 0) {
            return;
        }

        Eigen::MatrixXd M1(n1_, n2_ * n3_);
        for (size_t i = 0; i < n1_; ++i) {
            for (size_t j = 0; j < n2_; ++j) {
                for (size_t k = 0; k < n3_; ++k) {
                    M1(i, j * n3_ + k) = tensor(i, j, k);
                }
            }
        }

        Eigen::JacobiSVD<Eigen::MatrixXd> svd1(M1, Eigen::ComputeThinU | Eigen::ComputeThinV);
        r1_ = chooseRank(svd1.singularValues(), options.relative_svd_tol,
                         std::max(1, std::min(options.max_rank1, (int)std::min(M1.rows(), M1.cols()))));
        core1_ = svd1.matrixU().leftCols(r1_);
        Eigen::MatrixXd B = svd1.singularValues().head(r1_).asDiagonal() *
                            svd1.matrixV().leftCols(r1_).transpose();

        Eigen::MatrixXd M2(r1_ * n2_, n3_);
        for (size_t j = 0; j < n2_; ++j) {
            for (int a = 0; a < r1_; ++a) {
                for (size_t k = 0; k < n3_; ++k) {
                    M2(j * r1_ + a, k) = B(a, j * n3_ + k);
                }
            }
        }

        Eigen::JacobiSVD<Eigen::MatrixXd> svd2(M2, Eigen::ComputeThinU | Eigen::ComputeThinV);
        r2_ = chooseRank(svd2.singularValues(), options.relative_svd_tol,
                         std::max(1, std::min(options.max_rank2, (int)std::min(M2.rows(), M2.cols()))));
        Eigen::MatrixXd U2 = svd2.matrixU().leftCols(r2_);
        core2_.assign(n2_, Eigen::MatrixXd::Zero(r1_, r2_));
        for (size_t j = 0; j < n2_; ++j) {
            core2_[j] = U2.block(j * r1_, 0, r1_, r2_);
        }
        core3_ = svd2.singularValues().head(r2_).asDiagonal() *
                 svd2.matrixV().leftCols(r2_).transpose();
    }

    DenseTensor3 reconstruct() const {
        DenseTensor3 out(n1_, n2_, n3_);
        for (size_t i = 0; i < n1_; ++i) {
            for (size_t j = 0; j < n2_; ++j) {
                for (size_t k = 0; k < n3_; ++k) {
                    out(i, j, k) = (core1_.row(i) * core2_[j] * core3_.col(k))(0, 0);
                }
            }
        }
        return out;
    }

private:
    static int chooseRank(const Eigen::VectorXd& singular_values, double rel_tol, int max_rank) {
        if (singular_values.size() == 0) return 1;
        const double threshold = std::max(0.0, rel_tol) * singular_values(0);
        int rank = 0;
        for (int i = 0; i < singular_values.size(); ++i) {
            if (singular_values(i) > threshold && rank < max_rank) ++rank;
        }
        return std::max(1, rank);
    }

    size_t n1_, n2_, n3_;
    int r1_, r2_;
    Eigen::MatrixXd core1_;
    std::vector<Eigen::MatrixXd> core2_;
    Eigen::MatrixXd core3_;
};

static inline double AverageAnglesDeg(const std::vector<double>& vals) {
    if (vals.empty()) return 0.0;
    double s = 0.0, c = 0.0;
    for (size_t i = 0; i < vals.size(); ++i) {
        const double rad = vals[i] / 180.0 * M_PI;
        s += std::sin(rad);
        c += std::cos(rad);
    }
    return std::atan2(s, c) * 180.0 / M_PI;
}

}  // namespace

FourDoFPoseVector TensorTTSmooth4DoFSequence(const FourDoFPoseVector& poses,
                                             const TensorTT4DoFOptions& options) {
    if (poses.empty() || poses.size() == 1) {
        return poses;
    }

    const FourDoFPoseState& anchor = poses.front();
    const Eigen::Matrix3d anchor_R = Utility::ypr2R(Eigen::Vector3d(anchor.yaw, anchor.pitch, anchor.roll));
    DenseTensor3 tensor(poses.size(), 2, 3);
    for (size_t i = 0; i < poses.size(); ++i) {
        const Eigen::Vector3d rel_t = anchor_R.transpose() * (poses[i].t - anchor.t);
        tensor(i, 0, 0) = rel_t.x();
        tensor(i, 0, 1) = rel_t.y();
        tensor(i, 0, 2) = rel_t.z();
        tensor(i, 1, 0) = Utility::normalizeAngle(poses[i].yaw - anchor.yaw);
        tensor(i, 1, 1) = poses[i].pitch - anchor.pitch;
        tensor(i, 1, 2) = poses[i].roll - anchor.roll;
    }

    TensorTrain3 tt;
    tt.factorize(tensor, options);
    DenseTensor3 recon = tt.reconstruct();

    FourDoFPoseVector smoothed = poses;
    for (size_t i = 0; i < poses.size(); ++i) {
        const Eigen::Vector3d rel_t(recon(i, 0, 0), recon(i, 0, 1), recon(i, 0, 2));
        smoothed[i].t = anchor.t + anchor_R * rel_t;
        smoothed[i].yaw = Utility::normalizeAngle(anchor.yaw + recon(i, 1, 0));
        smoothed[i].pitch = anchor.pitch + recon(i, 1, 1);
        smoothed[i].roll = anchor.roll + recon(i, 1, 2);
    }
    return smoothed;
}

bool TensorTTRefineLoop4DoF(const FourDoFPoseVector& recent_poses,
                            const FourDoFPoseState& reference_pose,
                            Eigen::Matrix<double, 8, 1>& loop_info,
                            const TensorTT4DoFOptions& options,
                            double* consistency_score) {
    if (recent_poses.empty()) {
        if (consistency_score) *consistency_score = 0.0;
        return false;
    }

    const FourDoFPoseVector smoothed = TensorTTSmooth4DoFSequence(recent_poses, options);
    const FourDoFPoseState& current_smoothed = smoothed.back();

    const Eigen::Matrix3d ref_R = Utility::ypr2R(Eigen::Vector3d(reference_pose.yaw, reference_pose.pitch, reference_pose.roll));
    const Eigen::Matrix3d cur_R = Utility::ypr2R(Eigen::Vector3d(current_smoothed.yaw, current_smoothed.pitch, current_smoothed.roll));
    const Eigen::Vector3d pred_t = ref_R.transpose() * (current_smoothed.t - reference_pose.t);
    const Eigen::Matrix3d pred_R = ref_R.transpose() * cur_R;
    const Eigen::Quaterniond pred_q(pred_R);
    const double pred_yaw = Utility::normalizeAngle(current_smoothed.yaw - reference_pose.yaw);

    const Eigen::Vector3d meas_t(loop_info(0), loop_info(1), loop_info(2));
    const Eigen::Quaterniond meas_q(loop_info(3), loop_info(4), loop_info(5), loop_info(6));
    const double meas_yaw = loop_info(7);

    const double t_error = (meas_t - pred_t).norm();
    const double yaw_error = std::fabs(Utility::normalizeAngle(meas_yaw - pred_yaw));
    if (consistency_score) {
        *consistency_score = 1.0 / (1.0 + t_error + yaw_error / 10.0);
    }

    if (t_error > options.max_loop_translation_error || yaw_error > options.max_loop_yaw_error_deg) {
        return false;
    }

    const double alpha = std::max(0.0, std::min(1.0, options.loop_blend_weight));
    const Eigen::Vector3d blend_t = alpha * meas_t + (1.0 - alpha) * pred_t;
    Eigen::Quaterniond blend_q = pred_q.slerp(alpha, meas_q);
    blend_q.normalize();
    const double blend_yaw = Utility::normalizeAngle(alpha * meas_yaw + (1.0 - alpha) * pred_yaw);

    loop_info << blend_t.x(), blend_t.y(), blend_t.z(),
                 blend_q.w(), blend_q.x(), blend_q.y(), blend_q.z(),
                 blend_yaw;
    return true;
}
