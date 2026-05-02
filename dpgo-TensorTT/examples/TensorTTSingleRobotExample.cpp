#include <DPGO/DPGO_solver.h>
#include <DPGO/TensorTTPGO.h>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

using namespace DPGO;
using namespace std;

namespace {

double MeanStepTranslation(const PoseArray& poses) {
  if (poses.n() <= 1) return 0.0;
  double total = 0.0;
  for (unsigned int i = 1; i < poses.n(); ++i) {
    total += (poses.translation(i) - poses.translation(i - 1)).norm();
  }
  return total / static_cast<double>(poses.n() - 1);
}

double MeanStepRotationDeg(const PoseArray& poses) {
  if (poses.n() <= 1) return 0.0;
  double total = 0.0;
  for (unsigned int i = 1; i < poses.n(); ++i) {
    Matrix Rrel = poses.rotation(i - 1).transpose() * poses.rotation(i);
    double angle = 0.0;
    if (poses.d() == 2) {
      angle = std::abs(std::atan2(Rrel(1, 0), Rrel(0, 0)));
    } else {
      double c = 0.5 * (Rrel.trace() - 1.0);
      c = std::max(-1.0, std::min(1.0, c));
      angle = std::acos(c);
    }
    total += angle * 180.0 / 3.14159265358979323846;
  }
  return total / static_cast<double>(poses.n() - 1);
}

void WriteSummary(const std::string& filename,
                  const std::string& solver,
                  double runtime_ms,
                  double objective,
                  double mean_step_translation,
                  double mean_step_rotation_deg) {
  ofstream out(filename.c_str(), std::ios::app);
  if (out.tellp() == 0) {
    out << "solver,runtime_ms,objective,mean_step_translation,mean_step_rotation_deg\n";
  }
  out << solver << ","
      << runtime_ms << ","
      << objective << ","
      << mean_step_translation << ","
      << mean_step_rotation_deg << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    cout << "Tensor-TT vs original single-robot PGO example.\n";
    cout << "Usage: " << argv[0] << " [input .g2o file] [output_prefix]\n";
    return 1;
  }

  const string input_file = argv[1];
  const string output_prefix = argv[2];

  size_t num_poses = 0;
  vector<RelativeSEMeasurement> measurements = read_g2o_file(input_file, num_poses);
  if (measurements.empty()) {
    cerr << "Failed to read measurements from " << input_file << endl;
    return 1;
  }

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

  SimpleTimer timer;
  timer.tic();
  PoseArray baseline = solvePGO(measurements, opt_params, nullptr);
  const double baseline_runtime_ms = timer.toc();

  timer.tic();
  PoseArray tensor_tt = solveTensorTTPGO(measurements, opt_params, tt_params, nullptr);
  const double tensor_runtime_ms = timer.toc();

  const double baseline_obj = computePoseGraphObjective(measurements, baseline);
  const double tensor_obj = computePoseGraphObjective(measurements, tensor_tt);

  writePoseArrayToCsv(baseline, output_prefix + "_baseline_trajectory.csv");
  writePoseArrayToCsv(tensor_tt, output_prefix + "_tensor_tt_trajectory.csv");

  const string summary_file = output_prefix + "_summary.csv";
  WriteSummary(summary_file,
               "DPGO_Original",
               baseline_runtime_ms,
               baseline_obj,
               MeanStepTranslation(baseline),
               MeanStepRotationDeg(baseline));
  WriteSummary(summary_file,
               "DPGO_TensorTT",
               tensor_runtime_ms,
               tensor_obj,
               MeanStepTranslation(tensor_tt),
               MeanStepRotationDeg(tensor_tt));

  cout << "Wrote summary to " << summary_file << endl;
  cout << "Baseline objective: " << baseline_obj << ", runtime ms: " << baseline_runtime_ms << endl;
  cout << "Tensor-TT objective: " << tensor_obj << ", runtime ms: " << tensor_runtime_ms << endl;
  return 0;
}
