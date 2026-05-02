#include <DPGO/DPGO_solver.h>
#include <DPGO/TensorTTPGO.h>

#include <Eigen/Geometry>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace DPGO;
using namespace std;

namespace {

enum class ScenarioType {
  LOOP_2D,
  LOOP_3D,
  SPARSE_3D
};

string ScenarioName(ScenarioType type) {
  switch (type) {
    case ScenarioType::LOOP_2D: return "LOOP_2D";
    case ScenarioType::LOOP_3D: return "LOOP_3D";
    case ScenarioType::SPARSE_3D: return "SPARSE_3D";
  }
  return "UNKNOWN";
}

vector<double> ParseNoiseList(const string& noise_csv) {
  vector<double> noises;
  string token;
  stringstream ss(noise_csv);
  while (getline(ss, token, ',')) {
    if (!token.empty()) noises.push_back(atof(token.c_str()));
  }
  if (noises.empty()) noises.push_back(0.05);
  return noises;
}

Matrix RotZ(double theta) {
  Matrix R(2, 2);
  double c = cos(theta), s = sin(theta);
  R << c, -s, s, c;
  return R;
}

Matrix RpyToRot(double roll, double pitch, double yaw) {
  return (Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()) *
          Eigen::AngleAxisd(pitch, Eigen::Vector3d::UnitY()) *
          Eigen::AngleAxisd(roll, Eigen::Vector3d::UnitX())).toRotationMatrix();
}

PoseArray GenerateGroundTruth(ScenarioType scenario, size_t num_poses) {
  const size_t d = (scenario == ScenarioType::LOOP_2D) ? 2 : 3;
  PoseArray gt(static_cast<unsigned int>(d), static_cast<unsigned int>(num_poses));
  gt.pose(0) = Pose::Identity(static_cast<unsigned int>(d)).getData();

  if (d == 2) {
    double heading = 0.0;
    Vector pos = Vector::Zero(2);
    for (size_t i = 1; i < num_poses; ++i) {
      heading += 0.08 * std::sin(0.15 * static_cast<double>(i)) + 0.03;
      pos(0) += std::cos(heading);
      pos(1) += std::sin(heading);
      gt.rotation(static_cast<unsigned int>(i)) = RotZ(heading);
      gt.translation(static_cast<unsigned int>(i)) = pos;
    }
  } else if (scenario == ScenarioType::LOOP_3D) {
    for (size_t i = 1; i < num_poses; ++i) {
      const double t = static_cast<double>(i) / std::max<size_t>(1, num_poses - 1);
      Vector pos(3);
      pos << 8.0 * std::cos(2.0 * 3.14159265358979323846 * t),
             8.0 * std::sin(2.0 * 3.14159265358979323846 * t),
             2.0 * t;
      gt.rotation(static_cast<unsigned int>(i)) = RpyToRot(0.1 * std::sin(2.0 * t),
                                                           0.08 * std::cos(3.0 * t),
                                                           2.0 * 3.14159265358979323846 * t);
      gt.translation(static_cast<unsigned int>(i)) = pos;
    }
  } else {
    Vector pos = Vector::Zero(3);
    Matrix R = Matrix::Identity(3, 3);
    gt.rotation(0) = R;
    gt.translation(0) = pos;
    for (size_t i = 1; i < num_poses; ++i) {
      const double yaw = 0.05 + 0.02 * std::sin(0.1 * static_cast<double>(i));
      const double pitch = 0.01 * std::cos(0.07 * static_cast<double>(i));
      Matrix dR = RpyToRot(0.0, pitch, yaw);
      R = R * dR;
      pos += R * Eigen::Vector3d(1.0, 0.05 * std::sin(0.2 * static_cast<double>(i)), 0.02);
      gt.rotation(static_cast<unsigned int>(i)) = R;
      gt.translation(static_cast<unsigned int>(i)) = pos;
    }
  }

  return gt;
}

Vector NoiseVector(size_t d, double sigma, std::mt19937& rng) {
  std::normal_distribution<double> dist(0.0, sigma);
  Vector v = Vector::Zero(static_cast<Eigen::Index>(d));
  for (size_t i = 0; i < d; ++i) v(static_cast<Eigen::Index>(i)) = dist(rng);
  return v;
}

Matrix RotNoise(size_t d, double sigma, std::mt19937& rng) {
  if (d == 2) {
    std::normal_distribution<double> dist(0.0, sigma);
    return RotZ(dist(rng));
  }
  Vector w = NoiseVector(3, sigma, rng);
  double angle = w.norm();
  if (angle < 1e-12) return Matrix::Identity(3, 3);
  return Eigen::AngleAxisd(angle, w / angle).toRotationMatrix();
}

vector<RelativeSEMeasurement> BuildMeasurements(const PoseArray& gt,
                                                ScenarioType scenario,
                                                double noise,
                                                std::mt19937& rng) {
  const size_t d = gt.d();
  const double sigma_rot = noise;
  const double sigma_trans = noise * ((d == 2) ? 0.5 : 0.8);
  const double kappa = 1.0 / std::max(1e-6, sigma_rot * sigma_rot + 1e-4);
  const double tau = 1.0 / std::max(1e-6, sigma_trans * sigma_trans + 1e-4);

  vector<RelativeSEMeasurement> measurements;
  measurements.reserve(gt.n() * 2);

  for (unsigned int i = 0; i + 1 < gt.n(); ++i) {
    Pose Tij = Pose(gt.pose(i)).inverse() * Pose(gt.pose(i + 1));
    RelativeSEMeasurement m;
    m.r1 = 0; m.r2 = 0; m.p1 = i; m.p2 = i + 1;
    m.R = Tij.rotation() * RotNoise(d, sigma_rot, rng);
    m.t = Tij.translation() + NoiseVector(d, sigma_trans, rng);
    m.kappa = kappa; m.tau = tau; m.fixedWeight = true; m.weight = 1.0;
    measurements.push_back(m);
  }

  const size_t stride = (scenario == ScenarioType::SPARSE_3D) ? 10 : 6;
  const size_t span = (scenario == ScenarioType::SPARSE_3D) ? 18 : 10;
  for (size_t i = 0; i + span < gt.n(); i += stride) {
    Pose Tij = Pose(gt.pose(static_cast<unsigned int>(i))).inverse() *
               Pose(gt.pose(static_cast<unsigned int>(i + span)));
    RelativeSEMeasurement m;
    m.r1 = 0; m.r2 = 0; m.p1 = i; m.p2 = i + span;
    m.R = Tij.rotation() * RotNoise(d, sigma_rot, rng);
    m.t = Tij.translation() + NoiseVector(d, sigma_trans, rng);
    m.kappa = 0.8 * kappa; m.tau = 0.8 * tau; m.fixedWeight = false; m.weight = 1.0;
    measurements.push_back(m);
  }
  return measurements;
}

void AppendCsvRow(const string& filename,
                  const string& scenario,
                  const string& solver,
                  double noise,
                  size_t trial,
                  const TrajectoryErrorStats& stats,
                  double objective,
                  double runtime_ms) {
  ofstream out(filename.c_str(), ios::app);
  if (out.tellp() == 0) {
    out << "scenario,solver,noise,trial,mean_rot_err_deg,median_rot_err_deg,max_rot_err_deg,mean_trans_err,median_trans_err,max_trans_err,objective,runtime_ms\n";
  }
  out << scenario << "," << solver << "," << noise << "," << trial << ","
      << stats.mean_rotation_error_deg << "," << stats.median_rotation_error_deg << "," << stats.max_rotation_error_deg << ","
      << stats.mean_translation_error << "," << stats.median_translation_error << "," << stats.max_translation_error << ","
      << objective << "," << runtime_ms << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  const string output_csv = (argc > 1) ? argv[1] : "tensor_tt_dpgo_noise_sweep.csv";
  const size_t num_trials = (argc > 2) ? static_cast<size_t>(atoi(argv[2])) : 20;
  const size_t num_poses = (argc > 3) ? static_cast<size_t>(atoi(argv[3])) : 40;
  const vector<double> noises = ParseNoiseList((argc > 4) ? argv[4] : "0.02,0.05,0.1,0.2");

  ::remove(output_csv.c_str());

  vector<ScenarioType> scenarios;
  scenarios.push_back(ScenarioType::LOOP_2D);
  scenarios.push_back(ScenarioType::LOOP_3D);
  scenarios.push_back(ScenarioType::SPARSE_3D);

  ROptParameters opt_params;
  opt_params.verbose = false;
  opt_params.gradnorm_tol = 1e-1;
  opt_params.RTR_iterations = 50;
  opt_params.RTR_tCG_iterations = 500;

  TensorTTParameters tt_params;
  tt_params.window_size = 7;
  tt_params.max_rank1 = 8;
  tt_params.max_rank2 = 4;
  tt_params.svd_relative_tolerance = 1e-4;
  tt_params.outer_iterations = 2;
  tt_params.prior_kappa = 200.0;
  tt_params.prior_tau = 20.0;

  for (size_t s = 0; s < scenarios.size(); ++s) {
    for (size_t ni = 0; ni < noises.size(); ++ni) {
      for (size_t trial = 0; trial < num_trials; ++trial) {
        std::mt19937 rng(static_cast<uint32_t>(1337 + 1000 * s + 100 * ni + trial));
        PoseArray gt = GenerateGroundTruth(scenarios[s], num_poses);
        vector<RelativeSEMeasurement> measurements = BuildMeasurements(gt, scenarios[s], noises[ni], rng);

        SimpleTimer timer;
        timer.tic();
        PoseArray baseline = solvePGO(measurements, opt_params, nullptr);
        double baseline_ms = timer.toc();
        TrajectoryErrorStats baseline_stats = evaluateTrajectoryEstimate(baseline, gt);
        AppendCsvRow(output_csv,
                     ScenarioName(scenarios[s]),
                     "DPGO_Original",
                     noises[ni],
                     trial,
                     baseline_stats,
                     computePoseGraphObjective(measurements, baseline),
                     baseline_ms);

        timer.tic();
        PoseArray tensor_tt = solveTensorTTPGO(measurements, opt_params, tt_params, nullptr);
        double tensor_ms = timer.toc();
        TrajectoryErrorStats tensor_stats = evaluateTrajectoryEstimate(tensor_tt, gt);
        AppendCsvRow(output_csv,
                     ScenarioName(scenarios[s]),
                     "DPGO_TensorTT",
                     noises[ni],
                     trial,
                     tensor_stats,
                     computePoseGraphObjective(measurements, tensor_tt),
                     tensor_ms);
      }
    }
  }

  cout << "Wrote benchmark CSV to " << output_csv << endl;
  return 0;
}
