#include <DPGO/TensorTTPGO.h>
#include <DPGO/PoseGraph.h>
#include <DPGO/QuadraticOptimizer.h>
#include <DPGO/QuadraticProblem.h>
#include <DPGO/DPGO_utils.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <vector>

namespace DPGO {
namespace {

struct Tensor3 {
  size_t n1, n2, n3;
  std::vector<double> data;
  Tensor3() : n1(0), n2(0), n3(0) {}
  Tensor3(size_t a, size_t b, size_t c)
      : n1(a), n2(b), n3(c), data(a * b * c, 0.0) {}
  inline double& operator()(size_t i, size_t j, size_t k) {
    return data[(i * n2 + j) * n3 + k];
  }
  inline double operator()(size_t i, size_t j, size_t k) const {
    return data[(i * n2 + j) * n3 + k];
  }
};

struct TensorTT3 {
  size_t n1, n2, n3;
  size_t r1, r2;
  std::vector<double> g1;  // [n1 x r1]
  std::vector<double> g2;  // [r1 x n2 x r2]
  std::vector<double> g3;  // [r2 x n3]
};

inline size_t ClampRank(size_t wanted, size_t upper) {
  if (upper == 0) return 1;
  if (wanted == 0) return upper;
  return std::max<size_t>(1, std::min(wanted, upper));
}

size_t ChooseRank(const Eigen::VectorXd& singular_values,
                  double rel_tol,
                  size_t max_rank) {
  if (singular_values.size() == 0) return 1;
  const double ref = std::max(1e-12, singular_values(0));
  size_t rank = 0;
  for (Eigen::Index i = 0; i < singular_values.size(); ++i) {
    if (singular_values(i) >= rel_tol * ref) {
      rank = static_cast<size_t>(i + 1);
    }
  }
  if (rank == 0) rank = 1;
  rank = std::min(rank, max_rank == 0 ? static_cast<size_t>(singular_values.size()) : max_rank);
  return std::max<size_t>(1, rank);
}

TensorTT3 TensorToTT(const Tensor3& tensor,
                     size_t max_rank1,
                     size_t max_rank2,
                     double rel_tol) {
  TensorTT3 tt;
  tt.n1 = tensor.n1;
  tt.n2 = tensor.n2;
  tt.n3 = tensor.n3;

  Eigen::MatrixXd unfold1(static_cast<Eigen::Index>(tensor.n1),
                          static_cast<Eigen::Index>(tensor.n2 * tensor.n3));
  for (size_t i = 0; i < tensor.n1; ++i) {
    for (size_t j = 0; j < tensor.n2; ++j) {
      for (size_t k = 0; k < tensor.n3; ++k) {
        unfold1(static_cast<Eigen::Index>(i),
                static_cast<Eigen::Index>(j * tensor.n3 + k)) = tensor(i, j, k);
      }
    }
  }

  Eigen::JacobiSVD<Eigen::MatrixXd> svd1(unfold1, Eigen::ComputeThinU | Eigen::ComputeThinV);
  tt.r1 = ClampRank(ChooseRank(svd1.singularValues(), rel_tol, max_rank1),
                    static_cast<size_t>(svd1.singularValues().size()));
  Eigen::MatrixXd U1 = svd1.matrixU().leftCols(static_cast<Eigen::Index>(tt.r1));
  Eigen::VectorXd S1 = svd1.singularValues().head(static_cast<Eigen::Index>(tt.r1));
  Eigen::MatrixXd V1t = svd1.matrixV().leftCols(static_cast<Eigen::Index>(tt.r1)).transpose();

  tt.g1.assign(tt.n1 * tt.r1, 0.0);
  for (size_t i = 0; i < tt.n1; ++i) {
    for (size_t a = 0; a < tt.r1; ++a) {
      tt.g1[i * tt.r1 + a] = U1(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(a));
    }
  }

  Eigen::MatrixXd core2 = S1.asDiagonal() * V1t;
  Eigen::MatrixXd unfold2(static_cast<Eigen::Index>(tt.r1 * tt.n2),
                          static_cast<Eigen::Index>(tt.n3));
  for (size_t a = 0; a < tt.r1; ++a) {
    for (size_t j = 0; j < tt.n2; ++j) {
      for (size_t k = 0; k < tt.n3; ++k) {
        unfold2(static_cast<Eigen::Index>(a * tt.n2 + j),
                static_cast<Eigen::Index>(k)) =
            core2(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(j * tt.n3 + k));
      }
    }
  }

  Eigen::JacobiSVD<Eigen::MatrixXd> svd2(unfold2, Eigen::ComputeThinU | Eigen::ComputeThinV);
  tt.r2 = ClampRank(ChooseRank(svd2.singularValues(), rel_tol, max_rank2),
                    static_cast<size_t>(svd2.singularValues().size()));
  Eigen::MatrixXd U2 = svd2.matrixU().leftCols(static_cast<Eigen::Index>(tt.r2));
  Eigen::VectorXd S2 = svd2.singularValues().head(static_cast<Eigen::Index>(tt.r2));
  Eigen::MatrixXd V2t = svd2.matrixV().leftCols(static_cast<Eigen::Index>(tt.r2)).transpose();

  tt.g2.assign(tt.r1 * tt.n2 * tt.r2, 0.0);
  for (size_t a = 0; a < tt.r1; ++a) {
    for (size_t j = 0; j < tt.n2; ++j) {
      for (size_t b = 0; b < tt.r2; ++b) {
        tt.g2[(a * tt.n2 + j) * tt.r2 + b] =
            U2(static_cast<Eigen::Index>(a * tt.n2 + j), static_cast<Eigen::Index>(b));
      }
    }
  }

  Eigen::MatrixXd core3 = S2.asDiagonal() * V2t;
  tt.g3.assign(tt.r2 * tt.n3, 0.0);
  for (size_t b = 0; b < tt.r2; ++b) {
    for (size_t k = 0; k < tt.n3; ++k) {
      tt.g3[b * tt.n3 + k] = core3(static_cast<Eigen::Index>(b), static_cast<Eigen::Index>(k));
    }
  }

  return tt;
}

Tensor3 TTToTensor(const TensorTT3& tt) {
  Tensor3 tensor(tt.n1, tt.n2, tt.n3);
  for (size_t i = 0; i < tt.n1; ++i) {
    for (size_t j = 0; j < tt.n2; ++j) {
      for (size_t k = 0; k < tt.n3; ++k) {
        double value = 0.0;
        for (size_t a = 0; a < tt.r1; ++a) {
          for (size_t b = 0; b < tt.r2; ++b) {
            const double g1 = tt.g1[i * tt.r1 + a];
            const double g2 = tt.g2[(a * tt.n2 + j) * tt.r2 + b];
            const double g3 = tt.g3[b * tt.n3 + k];
            value += g1 * g2 * g3;
          }
        }
        tensor(i, j, k) = value;
      }
    }
  }
  return tensor;
}

Vector RotationToMinimal(const Matrix& R) {
  const size_t d = static_cast<size_t>(R.rows());
  if (d == 2) {
    Vector out(2);
    out.setZero();
    out(0) = std::atan2(R(1, 0), R(0, 0));
    return out;
  }
  if (d == 3) {
    CHECK_EQ(R.cols(), 3);
    const Eigen::Matrix3d R3 = R.topLeftCorner<3, 3>();
    const Eigen::AngleAxisd aa(R3);
    Vector out(3);
    if (!std::isfinite(aa.angle()) || std::abs(aa.angle()) < 1e-12) {
      out.setZero();
    } else {
      out = aa.angle() * aa.axis();
    }
    return out;
  }
  Vector out(d);
  out.setZero();
  return out;
}

Matrix MinimalToRotation(const Vector& w, size_t d) {
  if (d == 2) {
    const double theta = w.size() > 0 ? w(0) : 0.0;
    Matrix R(2, 2);
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    R << c, -s,
         s,  c;
    return R;
  }
  if (d == 3) {
    const double angle = w.norm();
    if (angle < 1e-12) return Matrix::Identity(3, 3);
    CHECK_EQ(w.size(), 3);
    const Eigen::Vector3d axis = w.head<3>() / angle;
    return Eigen::AngleAxisd(angle, axis).toRotationMatrix();
  }
  return Matrix::Identity(static_cast<Eigen::Index>(d), static_cast<Eigen::Index>(d));
}

Tensor3 PoseArrayToTensor(const PoseArray& poses) {
  const size_t n = poses.n();
  const size_t d = poses.d();
  Tensor3 tensor(n, 2, d);
  const Pose anchor(poses.pose(0));
  const Pose anchor_inv = anchor.inverse();
  for (size_t i = 0; i < n; ++i) {
    Pose rel = anchor_inv * Pose(poses.pose(static_cast<unsigned int>(i)));
    Vector rot = RotationToMinimal(rel.rotation());
    Vector tr = rel.translation();
    for (size_t k = 0; k < d; ++k) {
      tensor(i, 0, k) = (k < static_cast<size_t>(rot.size())) ? rot(static_cast<Eigen::Index>(k)) : 0.0;
      tensor(i, 1, k) = (k < static_cast<size_t>(tr.size())) ? tr(static_cast<Eigen::Index>(k)) : 0.0;
    }
  }
  return tensor;
}

PoseArray TensorToPoseArray(const Tensor3& tensor, const Pose& anchor) {
  const size_t n = tensor.n1;
  const size_t d = tensor.n3;
  PoseArray poses(static_cast<unsigned int>(d), static_cast<unsigned int>(n));
  poses.pose(0) = anchor.getData();
  for (size_t i = 0; i < n; ++i) {
    Vector rot = Vector::Zero(static_cast<Eigen::Index>(d));
    Vector tr = Vector::Zero(static_cast<Eigen::Index>(d));
    for (size_t k = 0; k < d; ++k) {
      rot(static_cast<Eigen::Index>(k)) = tensor(i, 0, k);
      tr(static_cast<Eigen::Index>(k)) = tensor(i, 1, k);
    }
    Pose rel(static_cast<unsigned int>(d));
    rel.rotation() = MinimalToRotation(rot, d);
    rel.translation() = tr;
    poses.pose(static_cast<unsigned int>(i)) = (anchor * rel).getData();
  }
  poses.pose(0) = anchor.getData();
  return poses;
}

double Median(std::vector<double> values) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const size_t n = values.size();
  if (n % 2 == 1) return values[n / 2];
  return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

}  // namespace

PoseArray alignPoseArrayToFirstPose(const PoseArray& poses) {
  const Pose first(poses.pose(0));
  const Pose first_inv = first.inverse();
  PoseArray aligned(poses.d(), poses.n());
  for (unsigned int i = 0; i < poses.n(); ++i) {
    aligned.pose(i) = (first_inv * Pose(poses.pose(i))).getData();
  }
  return aligned;
}

TrajectoryErrorStats evaluateTrajectoryEstimate(const PoseArray& estimate,
                                                const PoseArray& ground_truth) {
  CHECK_EQ(estimate.d(), ground_truth.d());
  CHECK_EQ(estimate.n(), ground_truth.n());
  PoseArray est = alignPoseArrayToFirstPose(estimate);
  PoseArray gt = alignPoseArrayToFirstPose(ground_truth);
  std::vector<double> rot_errors;
  std::vector<double> trans_errors;
  rot_errors.reserve(est.n());
  trans_errors.reserve(est.n());
  for (unsigned int i = 0; i < est.n(); ++i) {
    Matrix Rerr = gt.rotation(i).transpose() * est.rotation(i);
    double angle_rad = 0.0;
    if (est.d() == 2) {
      angle_rad = std::abs(std::atan2(Rerr(1, 0), Rerr(0, 0)));
    } else {
      double cos_angle = 0.5 * (Rerr.trace() - 1.0);
      cos_angle = std::max(-1.0, std::min(1.0, cos_angle));
      angle_rad = std::acos(cos_angle);
    }
    rot_errors.push_back(angle_rad * 180.0 / 3.14159265358979323846);
    trans_errors.push_back((est.translation(i) - gt.translation(i)).norm());
  }
  TrajectoryErrorStats stats;
  stats.mean_rotation_error_deg = std::accumulate(rot_errors.begin(), rot_errors.end(), 0.0) /
                                  std::max<size_t>(1, rot_errors.size());
  stats.median_rotation_error_deg = Median(rot_errors);
  stats.max_rotation_error_deg = *std::max_element(rot_errors.begin(), rot_errors.end());
  stats.mean_translation_error = std::accumulate(trans_errors.begin(), trans_errors.end(), 0.0) /
                                 std::max<size_t>(1, trans_errors.size());
  stats.median_translation_error = Median(trans_errors);
  stats.max_translation_error = *std::max_element(trans_errors.begin(), trans_errors.end());
  return stats;
}

double computePoseGraphObjective(const std::vector<RelativeSEMeasurement>& measurements,
                                 const PoseArray& poses) {
  double cost = 0.0;
  for (const auto& m : measurements) {
    cost += computeMeasurementError(m,
                                    poses.rotation(static_cast<unsigned int>(m.p1)),
                                    poses.translation(static_cast<unsigned int>(m.p1)),
                                    poses.rotation(static_cast<unsigned int>(m.p2)),
                                    poses.translation(static_cast<unsigned int>(m.p2)));
  }
  return cost;
}

PoseArray tensorTTSmoothPoses(const PoseArray& poses,
                              const TensorTTParameters& params) {
  CHECK(poses.n() > 0);
  const size_t n = poses.n();
  const size_t d = poses.d();
  const size_t window = std::max<size_t>(1, std::min(params.window_size, n));
  const Tensor3 global = PoseArrayToTensor(poses);
  Tensor3 accum(n, 2, d);
  Tensor3 weight(n, 2, d);

  if (n == 1 || window == 1) {
    return poses;
  }

  size_t num_windows = 0;
  for (size_t start = 0; start + window <= n; ++start) {
    Tensor3 local(window, 2, d);
    for (size_t i = 0; i < window; ++i) {
      for (size_t j = 0; j < 2; ++j) {
        for (size_t k = 0; k < d; ++k) {
          local(i, j, k) = global(start + i, j, k);
        }
      }
    }
    const TensorTT3 tt = TensorToTT(local,
                                    params.max_rank1,
                                    params.max_rank2,
                                    params.svd_relative_tolerance);
    const Tensor3 recon = TTToTensor(tt);
    for (size_t i = 0; i < window; ++i) {
      for (size_t j = 0; j < 2; ++j) {
        for (size_t k = 0; k < d; ++k) {
          accum(start + i, j, k) += recon(i, j, k);
          weight(start + i, j, k) += 1.0;
        }
      }
    }
    ++num_windows;
  }

  if (num_windows == 0) {
    return poses;
  }

  Tensor3 smooth(n, 2, d);
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < 2; ++j) {
      for (size_t k = 0; k < d; ++k) {
        const double w = weight(i, j, k);
        smooth(i, j, k) = (w > 0.0) ? (accum(i, j, k) / w) : global(i, j, k);
      }
    }
  }

  const Pose anchor(poses.pose(0));
  PoseArray out = TensorToPoseArray(smooth, anchor);
  out.pose(0) = poses.pose(0);
  return out;
}

PoseArray solveTensorTTPGO(const std::vector<RelativeSEMeasurement>& measurements,
                           const ROptParameters& opt_params,
                           const TensorTTParameters& tt_params,
                           const PoseArray* T0) {
  size_t dimension = 0;
  size_t num_poses = 0;
  get_dimension_and_num_poses(measurements, dimension, num_poses);
  CHECK_GT(num_poses, 0u);
  PoseArray current = solvePGO(measurements, opt_params, T0);

  for (size_t outer = 0; outer < std::max<size_t>(1, tt_params.outer_iterations); ++outer) {
    PoseArray smoothed = tensorTTSmoothPoses(current, tt_params);

    auto pose_graph = std::make_shared<PoseGraph>(measurements[0].r1,
                                                  static_cast<unsigned int>(dimension),
                                                  static_cast<unsigned int>(dimension));
    pose_graph->setMeasurements(measurements);
    pose_graph->setPriorPrecision(tt_params.prior_kappa, tt_params.prior_tau);
    for (size_t i = 0; i < num_poses; ++i) {
      pose_graph->setPrior(static_cast<unsigned int>(i), Pose(smoothed.pose(static_cast<unsigned int>(i))));
    }

    QuadraticProblem problem(pose_graph);
    QuadraticOptimizer optimizer(&problem, opt_params);
    current.setData(optimizer.optimize(smoothed.getData()));

    if (tt_params.verbose) {
      LOG(INFO) << "[TensorTTPGO] Outer iteration " << outer
                << " objective=" << computePoseGraphObjective(measurements, current);
    }
  }

  return current;
}

void writePoseArrayToCsv(const PoseArray& poses, const std::string& filename) {
  std::ofstream out(filename.c_str());
  if (!out.is_open()) {
    LOG(WARNING) << "Unable to open " << filename << " for writing.";
    return;
  }
  out << "index";
  for (unsigned int r = 0; r < poses.d(); ++r) {
    out << ",t" << r;
  }
  if (poses.d() == 2) {
    out << ",theta";
  } else {
    out << ",rot_x,rot_y,rot_z";
  }
  out << "\n";
  for (unsigned int i = 0; i < poses.n(); ++i) {
    out << i;
    for (unsigned int r = 0; r < poses.d(); ++r) {
      out << "," << poses.translation(i)(r);
    }
    Vector rot = RotationToMinimal(poses.rotation(i));
    if (poses.d() == 2) {
      out << "," << rot(0);
    } else {
      out << "," << rot(0) << "," << rot(1) << "," << rot(2);
    }
    out << "\n";
  }
}

}  // namespace DPGO
