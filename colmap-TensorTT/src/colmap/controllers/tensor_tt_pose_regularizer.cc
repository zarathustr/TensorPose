// Copyright (c), ETH Zurich and UNC Chapel Hill.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.
//
//     * Redistributions in binary form must reproduce the above copyright
//       notice, this list of conditions and the following disclaimer in the
//       documentation and/or other materials provided with the distribution.
//
//     * Neither the name of ETH Zurich and UNC Chapel Hill nor the names of
//       its contributors may be used to endorse or promote products derived
//       from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

#include "colmap/controllers/tensor_tt_pose_regularizer.h"

#include "colmap/scene/frame.h"
#include "colmap/sfm/observation_manager.h"
#include "colmap/util/logging.h"
#include "colmap/util/timer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/SVD>

namespace colmap {
namespace {

using Vector6d = Eigen::Matrix<double, 6, 1>;

class DenseTensor3 {
 public:
  DenseTensor3() = default;

  DenseTensor3(const size_t dim1,
               const size_t dim2,
               const size_t dim3,
               const double initial_value = 0.0)
      : dim1_(dim1), dim2_(dim2), dim3_(dim3), data_(dim1 * dim2 * dim3, initial_value) {}

  double& operator()(const size_t i, const size_t j, const size_t k) {
    return data_.at((i * dim2_ + j) * dim3_ + k);
  }

  double operator()(const size_t i, const size_t j, const size_t k) const {
    return data_.at((i * dim2_ + j) * dim3_ + k);
  }

  size_t dim1() const { return dim1_; }
  size_t dim2() const { return dim2_; }
  size_t dim3() const { return dim3_; }

 private:
  size_t dim1_ = 0;
  size_t dim2_ = 0;
  size_t dim3_ = 0;
  std::vector<double> data_;
};

struct TensorTrainOptionsInternal {
  double relative_svd_tol = 1e-4;
  size_t max_rank1 = 8;
  size_t max_rank2 = 8;
};

class TensorTrain3 {
 public:
  void Factorize(const DenseTensor3& tensor,
                 const TensorTrainOptionsInternal& options) {
    if (tensor.dim1() == 0 || tensor.dim2() == 0 || tensor.dim3() == 0) {
      throw std::invalid_argument("TensorTrain3::Factorize received an empty tensor");
    }

    n1_ = tensor.dim1();
    n2_ = tensor.dim2();
    n3_ = tensor.dim3();

    const size_t cap_r1 =
        std::max<size_t>(1, std::min({options.max_rank1, n1_, n2_ * n3_}));
    const size_t cap_r2 = std::max<size_t>(
        1, std::min({options.max_rank2, cap_r1 * n2_, n3_}));

    Eigen::MatrixXd M1(n1_, n2_ * n3_);
    for (size_t i = 0; i < n1_; ++i) {
      for (size_t j = 0; j < n2_; ++j) {
        for (size_t k = 0; k < n3_; ++k) {
          M1(static_cast<Eigen::Index>(i),
             static_cast<Eigen::Index>(j * n3_ + k)) = tensor(i, j, k);
        }
      }
    }

    Eigen::JacobiSVD<Eigen::MatrixXd> svd1(
        M1, Eigen::ComputeThinU | Eigen::ComputeThinV);
    r1_ = ChooseRank(svd1.singularValues(), options.relative_svd_tol, cap_r1);
    core1_ = svd1.matrixU().leftCols(static_cast<Eigen::Index>(r1_));

    Eigen::MatrixXd B =
        svd1.singularValues().head(static_cast<Eigen::Index>(r1_)).asDiagonal() *
        svd1.matrixV().leftCols(static_cast<Eigen::Index>(r1_)).transpose();

    Eigen::MatrixXd M2(static_cast<Eigen::Index>(r1_ * n2_),
                       static_cast<Eigen::Index>(n3_));
    for (size_t j = 0; j < n2_; ++j) {
      for (size_t a = 0; a < r1_; ++a) {
        for (size_t k = 0; k < n3_; ++k) {
          M2(static_cast<Eigen::Index>(j * r1_ + a),
             static_cast<Eigen::Index>(k)) =
              B(static_cast<Eigen::Index>(a),
                static_cast<Eigen::Index>(j * n3_ + k));
        }
      }
    }

    Eigen::JacobiSVD<Eigen::MatrixXd> svd2(
        M2, Eigen::ComputeThinU | Eigen::ComputeThinV);
    r2_ = ChooseRank(svd2.singularValues(), options.relative_svd_tol, cap_r2);

    const Eigen::MatrixXd U2r =
        svd2.matrixU().leftCols(static_cast<Eigen::Index>(r2_));
    core2_.assign(
        n2_,
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(r1_),
                              static_cast<Eigen::Index>(r2_)));
    for (size_t j = 0; j < n2_; ++j) {
      core2_[j] = U2r.block(static_cast<Eigen::Index>(j * r1_),
                            0,
                            static_cast<Eigen::Index>(r1_),
                            static_cast<Eigen::Index>(r2_));
    }

    core3_ =
        svd2.singularValues().head(static_cast<Eigen::Index>(r2_)).asDiagonal() *
        svd2.matrixV().leftCols(static_cast<Eigen::Index>(r2_)).transpose();
  }

  void Round(const TensorTrainOptionsInternal& options) {
    if (n1_ == 0 || n2_ == 0 || n3_ == 0) {
      return;
    }
    const DenseTensor3 dense = Reconstruct();
    Factorize(dense, options);
  }

  DenseTensor3 Reconstruct() const {
    DenseTensor3 tensor(n1_, n2_, n3_, 0.0);
    for (size_t i = 0; i < n1_; ++i) {
      for (size_t j = 0; j < n2_; ++j) {
        for (size_t k = 0; k < n3_; ++k) {
          tensor(i, j, k) = Value(i, j, k);
        }
      }
    }
    return tensor;
  }

  size_t rank1() const { return r1_; }
  size_t rank2() const { return r2_; }

 private:
  static size_t ChooseRank(const Eigen::VectorXd& singular_values,
                           const double relative_tol,
                           const size_t max_rank) {
    if (singular_values.size() == 0) {
      return 1;
    }
    const double lead = singular_values(0);
    const double threshold = std::max(0.0, relative_tol) * lead;
    size_t rank = 0;
    for (Eigen::Index i = 0; i < singular_values.size(); ++i) {
      if (singular_values(i) > threshold && rank < max_rank) {
        ++rank;
      }
    }
    return std::max<size_t>(1, rank);
  }

  double Value(const size_t i, const size_t j, const size_t k) const {
    const Eigen::MatrixXd scalar =
        core1_.row(static_cast<Eigen::Index>(i)) * core2_.at(j) *
        core3_.col(static_cast<Eigen::Index>(k));
    return scalar(0, 0);
  }

  size_t n1_ = 0;
  size_t n2_ = 0;
  size_t n3_ = 0;
  size_t r1_ = 1;
  size_t r2_ = 1;
  Eigen::MatrixXd core1_;
  std::vector<Eigen::MatrixXd> core2_;
  Eigen::MatrixXd core3_;
};

Eigen::Vector3d QuaternionToRotationVector(const Eigen::Quaterniond& q_in) {
  Eigen::Quaterniond q = q_in.normalized();
  if (q.w() < 0.0) {
    q.coeffs() *= -1.0;
  }

  const double sin_half_theta = q.vec().norm();
  const double cos_half_theta = std::max(-1.0, std::min(1.0, q.w()));
  const double theta = 2.0 * std::atan2(sin_half_theta, cos_half_theta);
  if (sin_half_theta < 1e-12 || theta < 1e-12) {
    return 2.0 * q.vec();
  }
  return (theta / sin_half_theta) * q.vec();
}

Eigen::Quaterniond QuaternionFromRotationVector(
    const Eigen::Vector3d& rotvec) {
  const double theta = rotvec.norm();
  if (theta < 1e-12) {
    Eigen::Quaterniond q;
    q.coeffs() << 0.5 * rotvec.x(), 0.5 * rotvec.y(), 0.5 * rotvec.z(), 1.0;
    q.normalize();
    return q;
  }

  const Eigen::Vector3d axis = rotvec / theta;
  return Eigen::Quaterniond(Eigen::AngleAxisd(theta, axis)).normalized();
}

Vector6d ToRelativePoseVector(const Rigid3d& anchor_cam_from_world,
                              const Rigid3d& cam_from_world) {
  const Rigid3d relative = cam_from_world * Inverse(anchor_cam_from_world);
  Vector6d vector;
  vector.head<3>() = QuaternionToRotationVector(relative.rotation());
  vector.tail<3>() = relative.translation();
  return vector;
}

Rigid3d FromRelativePoseVector(const Rigid3d& anchor_cam_from_world,
                               const Vector6d& vector) {
  const Rigid3d relative(QuaternionFromRotationVector(vector.head<3>()),
                         vector.tail<3>());
  return relative * anchor_cam_from_world;
}

struct PoseAccumulator {
  Eigen::Vector4d quat_sum = Eigen::Vector4d::Zero();
  Eigen::Vector3d trans_sum = Eigen::Vector3d::Zero();
  Eigen::Quaterniond ref_quaternion = Eigen::Quaterniond::Identity();
  bool has_reference = false;
  size_t count = 0;
};

void AccumulatePose(const Rigid3d& pose, PoseAccumulator* accumulator) {
  Eigen::Quaterniond quaternion = pose.rotation().normalized();
  if (!accumulator->has_reference) {
    accumulator->ref_quaternion = quaternion;
    accumulator->has_reference = true;
  }
  if (accumulator->ref_quaternion.coeffs().dot(quaternion.coeffs()) < 0.0) {
    quaternion.coeffs() *= -1.0;
  }
  accumulator->quat_sum += quaternion.coeffs();
  accumulator->trans_sum += pose.translation();
  accumulator->count += 1;
}

Rigid3d FinalizePose(const PoseAccumulator& accumulator,
                     const Rigid3d& fallback_pose) {
  if (accumulator.count == 0) {
    return fallback_pose;
  }

  Eigen::Quaterniond quaternion;
  quaternion.coeffs() = accumulator.quat_sum;
  if (quaternion.norm() < 1e-12) {
    quaternion = fallback_pose.rotation();
  } else {
    quaternion.normalize();
  }
  const Eigen::Vector3d translation =
      accumulator.trans_sum / static_cast<double>(accumulator.count);
  return Rigid3d(quaternion, translation);
}

void RunGlobalBundleAdjustment(const BundleAdjustmentOptions& ba_options,
                               Reconstruction* reconstruction) {
  THROW_CHECK_NOTNULL(reconstruction);
  if (reconstruction->NumRegFrames() < 2) {
    reconstruction->UpdatePoint3DErrors();
    return;
  }

  ObservationManager(*reconstruction).FilterObservationsWithNegativeDepth();

  BundleAdjustmentConfig ba_config;
  for (const image_t image_id : reconstruction->RegImageIds()) {
    ba_config.AddImage(image_id);
  }
  ba_config.FixGauge(BundleAdjustmentGauge::TWO_CAMS_FROM_WORLD);

  std::unique_ptr<BundleAdjuster> bundle_adjuster =
      CreateDefaultBundleAdjuster(ba_options, ba_config, *reconstruction);
  bundle_adjuster->Solve();
  reconstruction->UpdatePoint3DErrors();
}

}  // namespace

bool ApplyTensorTTPoseRegularization(const TensorTTOptions& options,
                                     const BundleAdjustmentOptions& ba_options,
                                     Reconstruction* reconstruction) {
  THROW_CHECK_NOTNULL(reconstruction);

  if (!options.enabled) {
    return false;
  }

  std::vector<image_t> reg_image_ids = reconstruction->RegImageIds();
  if (reg_image_ids.size() < 2) {
    LOG(INFO) << "Skipping Tensor-TT pose regularization because the model has "
              << reg_image_ids.size() << " registered image(s).";
    return false;
  }

  TensorTrainOptionsInternal tt_options;
  tt_options.relative_svd_tol = std::max(0.0, options.relative_svd_tol);
  tt_options.max_rank1 =
      static_cast<size_t>(std::max(1, options.max_rank1));
  tt_options.max_rank2 =
      static_cast<size_t>(std::max(1, options.max_rank2));
  const size_t window_size = static_cast<size_t>(std::max(2, options.window_size));

  std::vector<std::pair<std::string, image_t>> ordered_images;
  ordered_images.reserve(reg_image_ids.size());
  for (const image_t image_id : reg_image_ids) {
    ordered_images.emplace_back(reconstruction->Image(image_id).Name(), image_id);
  }
  std::sort(ordered_images.begin(),
            ordered_images.end(),
            [](const auto& left, const auto& right) {
              if (left.first == right.first) {
                return left.second < right.second;
              }
              return left.first < right.first;
            });

  std::vector<PoseAccumulator> accumulators(ordered_images.size());
  size_t num_windows = 0;
  double rank1_sum = 0.0;
  double rank2_sum = 0.0;
  Timer timer;
  timer.Start();

  for (size_t start = 0; start < ordered_images.size(); ++start) {
    const size_t end = std::min(ordered_images.size(), start + window_size);
    const size_t length = end - start;
    if (length < 2) {
      continue;
    }

    const image_t anchor_image_id = ordered_images[start].second;
    const Rigid3d anchor_pose = reconstruction->Image(anchor_image_id).CamFromWorld();

    DenseTensor3 tensor(length, 1, 6, 0.0);
    for (size_t ell = 0; ell < length; ++ell) {
      const image_t image_id = ordered_images[start + ell].second;
      const Rigid3d pose = reconstruction->Image(image_id).CamFromWorld();
      const Vector6d pose_vector = ToRelativePoseVector(anchor_pose, pose);
      for (size_t d = 0; d < 6; ++d) {
        tensor(ell, 0, d) = pose_vector(static_cast<Eigen::Index>(d));
      }
    }

    TensorTrain3 tt;
    tt.Factorize(tensor, tt_options);
    tt.Round(tt_options);
    rank1_sum += static_cast<double>(tt.rank1());
    rank2_sum += static_cast<double>(tt.rank2());
    num_windows += 1;

    const DenseTensor3 reconstructed_tensor = tt.Reconstruct();
    for (size_t ell = 0; ell < length; ++ell) {
      Vector6d smoothed_vector;
      for (size_t d = 0; d < 6; ++d) {
        smoothed_vector(static_cast<Eigen::Index>(d)) =
            reconstructed_tensor(ell, 0, d);
      }
      const Rigid3d smoothed_pose =
          FromRelativePoseVector(anchor_pose, smoothed_vector);
      AccumulatePose(smoothed_pose, &accumulators[start + ell]);
    }
  }

  double mean_translation_shift = 0.0;
  double max_translation_shift = 0.0;
  double mean_rotation_shift_deg = 0.0;
  double max_rotation_shift_deg = 0.0;
  constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;

  for (size_t idx = 0; idx < ordered_images.size(); ++idx) {
    const image_t image_id = ordered_images[idx].second;
    Image& image = reconstruction->Image(image_id);
    Frame* frame = image.FramePtr();
    THROW_CHECK_NOTNULL(frame);

    const Rigid3d old_pose = image.CamFromWorld();
    const Rigid3d new_pose = FinalizePose(accumulators[idx], old_pose);

    const Eigen::Vector3d translation_delta =
        new_pose.translation() - old_pose.translation();
    const double translation_shift = translation_delta.norm();
    mean_translation_shift += translation_shift;
    max_translation_shift = std::max(max_translation_shift, translation_shift);

    Eigen::Quaterniond delta_q =
        (new_pose.rotation() * old_pose.rotation().inverse()).normalized();
    if (delta_q.w() < 0.0) {
      delta_q.coeffs() *= -1.0;
    }
    const double rotation_shift_deg =
        std::abs(Eigen::AngleAxisd(delta_q).angle()) * kRadToDeg;
    mean_rotation_shift_deg += rotation_shift_deg;
    max_rotation_shift_deg = std::max(max_rotation_shift_deg, rotation_shift_deg);

    frame->SetCamFromWorld(image.CameraId(), new_pose);
  }

  mean_translation_shift /= static_cast<double>(ordered_images.size());
  mean_rotation_shift_deg /= static_cast<double>(ordered_images.size());

  if (options.refine_with_global_ba) {
    RunGlobalBundleAdjustment(ba_options, reconstruction);
  } else {
    reconstruction->UpdatePoint3DErrors();
  }

  timer.Pause();

  LOG(INFO) << "Tensor-TT pose regularization applied to "
            << ordered_images.size() << " registered images using "
            << num_windows << " overlapping windows. mean_rank1="
            << (num_windows > 0 ? rank1_sum / static_cast<double>(num_windows)
                                : 0.0)
            << ", mean_rank2="
            << (num_windows > 0 ? rank2_sum / static_cast<double>(num_windows)
                                : 0.0)
            << ", mean_rotation_shift_deg=" << mean_rotation_shift_deg
            << ", max_rotation_shift_deg=" << max_rotation_shift_deg
            << ", mean_translation_shift=" << mean_translation_shift
            << ", max_translation_shift=" << max_translation_shift
            << ", elapsed_sec=" << timer.ElapsedSeconds();

  return true;
}

}  // namespace colmap
