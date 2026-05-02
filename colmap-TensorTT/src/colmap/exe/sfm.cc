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

#include "colmap/exe/sfm.h"

#include "colmap/controllers/automatic_reconstruction.h"
#include "colmap/controllers/bundle_adjustment.h"
#include "colmap/controllers/global_pipeline.h"
#include "colmap/controllers/hierarchical_pipeline.h"
#include "colmap/controllers/option_manager.h"
#include "colmap/controllers/rotation_averaging.h"
#include "colmap/estimators/solvers/similarity_transform.h"
#include "colmap/estimators/view_graph_calibration.h"
#include "colmap/exe/gui.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/sfm/observation_manager.h"
#include "colmap/util/file.h"
#include "colmap/util/misc.h"
#include "colmap/util/opengl_utils.h"
#include "colmap/util/timer.h"

#include <boost/property_tree/json_parser.hpp>
#include <boost/property_tree/ptree.hpp>

#include <fstream>
#include <iomanip>
#include <limits>

namespace colmap {
namespace {

std::pair<std::vector<image_t>, std::vector<Eigen::Vector3d>>
ExtractExistingImages(const Reconstruction& reconstruction) {
  std::vector<image_t> fixed_image_ids = reconstruction.RegImageIds();
  std::vector<Eigen::Vector3d> orig_fixed_image_positions;
  orig_fixed_image_positions.reserve(fixed_image_ids.size());
  for (const image_t image_id : fixed_image_ids) {
    orig_fixed_image_positions.push_back(
        reconstruction.Image(image_id).ProjectionCenter());
  }
  return {std::move(fixed_image_ids), std::move(orig_fixed_image_positions)};
}

void UpdateDatabasePosePriorsCovariance(
    const std::filesystem::path& database_path,
    const Eigen::Matrix3d& covariance) {
  auto database = Database::Open(database_path);
  DatabaseTransaction database_transaction(database.get());

  LOG(INFO)
      << "Setting up database pose priors with the same covariance matrix: \n"
      << covariance << '\n';

  for (auto& pose_prior : database->ReadAllPosePriors()) {
    pose_prior.position_covariance = covariance;
    database->UpdatePosePrior(pose_prior);
  }
}

}  // namespace


struct AutomaticReconstructionCLIInputs {
  AutomaticReconstructionController::Options reconstruction_options;
  std::filesystem::path image_list_path;
  std::string data_type = "individual";
  std::string quality = "high";
  std::string feature = "sift";
  std::string mapper = "incremental";
  std::string mesher = "poisson";
};

struct ReconstructionComparisonSummary {
  std::string method;
  bool tensor_tt_enabled = false;
  double preprocessing_runtime_sec = 0.0;
  double method_runtime_sec = 0.0;
  double total_runtime_sec = 0.0;
  size_t num_models = 0;
  size_t best_model_idx = 0;
  size_t num_reg_images = 0;
  size_t num_points3D = 0;
  size_t num_observations = 0;
  double mean_track_length = 0.0;
  double mean_observations_per_reg_image = 0.0;
  double mean_reprojection_error = 0.0;
  std::string workspace_path;
  std::string sparse_model_path;
  std::string trajectory_csv_path;
};

std::string EscapeCSVField(const std::string& value) {
  std::string escaped = value;
  size_t pos = 0;
  while ((pos = escaped.find('"', pos)) != std::string::npos) {
    escaped.insert(pos, 1, '"');
    pos += 2;
  }
  return std::string("\"") + escaped + "\"";
}

void AddAutomaticReconstructionCLIOptions(
    OptionManager* options, AutomaticReconstructionCLIInputs* inputs) {
  options->AddRequiredOption("workspace_path",
                             &inputs->reconstruction_options.workspace_path);
  options->AddRequiredOption("image_path",
                             &inputs->reconstruction_options.image_path);
  options->AddDefaultOption("image_list_path", &inputs->image_list_path);
  options->AddDefaultOption("mask_path",
                            &inputs->reconstruction_options.mask_path);
  options->AddDefaultOption("vocab_tree_path",
                            &inputs->reconstruction_options.vocab_tree_path);
  options->AddDefaultOption(
      "data_type", &inputs->data_type, "{individual, video, internet}");
  options->AddDefaultOption("quality",
                            &inputs->quality,
                            "{low, medium, high, extreme}");
  options->AddDefaultOption("camera_model",
                            &inputs->reconstruction_options.camera_model);
  options->AddDefaultOption("single_camera",
                            &inputs->reconstruction_options.single_camera);
  options->AddDefaultOption(
      "single_camera_per_folder",
      &inputs->reconstruction_options.single_camera_per_folder);
  options->AddDefaultOption("camera_params",
                            &inputs->reconstruction_options.camera_params);
  options->AddDefaultOption("extraction",
                            &inputs->reconstruction_options.extraction);
  options->AddDefaultOption("matching",
                            &inputs->reconstruction_options.matching);
  options->AddDefaultOption("sparse",
                            &inputs->reconstruction_options.sparse);
  options->AddDefaultOption("dense", &inputs->reconstruction_options.dense);
  options->AddDefaultOption("feature", &inputs->feature, "{sift, aliked}");
  options->AddDefaultOption(
      "mapper", &inputs->mapper, "{incremental, hierarchical, global}");
  options->AddDefaultOption("mesher", &inputs->mesher, "{poisson, delaunay}");
  options->AddDefaultOption("tensor_tt",
                            &inputs->reconstruction_options.tensor_tt.enabled);
  options->AddDefaultOption(
      "tensor_tt_window_size",
      &inputs->reconstruction_options.tensor_tt.window_size);
  options->AddDefaultOption(
      "tensor_tt_relative_svd_tol",
      &inputs->reconstruction_options.tensor_tt.relative_svd_tol);
  options->AddDefaultOption(
      "tensor_tt_max_rank1",
      &inputs->reconstruction_options.tensor_tt.max_rank1);
  options->AddDefaultOption(
      "tensor_tt_max_rank2",
      &inputs->reconstruction_options.tensor_tt.max_rank2);
  options->AddDefaultOption(
      "tensor_tt_refine_with_global_ba",
      &inputs->reconstruction_options.tensor_tt.refine_with_global_ba);
  options->AddDefaultOption("num_threads",
                            &inputs->reconstruction_options.num_threads);
  options->AddDefaultOption("random_seed",
                            &inputs->reconstruction_options.random_seed);
  options->AddDefaultOption("use_gpu",
                            &inputs->reconstruction_options.use_gpu);
  options->AddDefaultOption("gpu_index",
                            &inputs->reconstruction_options.gpu_index);
}

void FinalizeAutomaticReconstructionCLIInputs(
    AutomaticReconstructionCLIInputs* inputs) {
  if (!inputs->image_list_path.empty()) {
    inputs->reconstruction_options.image_names =
        ReadTextFileLines(inputs->image_list_path);
  }

  StringToUpper(&inputs->data_type);
  inputs->reconstruction_options.data_type =
      AutomaticReconstructionController::DataTypeFromString(inputs->data_type);

  StringToUpper(&inputs->quality);
  inputs->reconstruction_options.quality =
      AutomaticReconstructionController::QualityFromString(inputs->quality);

  StringToUpper(&inputs->feature);
  inputs->reconstruction_options.feature =
      AutomaticReconstructionController::FeatureFromString(inputs->feature);

  StringToUpper(&inputs->mapper);
  inputs->reconstruction_options.mapper =
      AutomaticReconstructionController::MapperFromString(inputs->mapper);

  StringToUpper(&inputs->mesher);
  inputs->reconstruction_options.mesher =
      AutomaticReconstructionController::MesherFromString(inputs->mesher);
}

void RunAutomaticControllerWithOptionalOpenGL(
    int argc,
    char** argv,
    AutomaticReconstructionController* controller,
    QApplication** app) {
  if (controller->RequiresOpenGL()) {
    if (*app == nullptr) {
      *app = new QApplication(argc, argv);
    }
    controller->Setup();
    RunThreadWithOpenGLContext(controller);
  } else {
    controller->Setup();
    controller->Start();
    controller->Wait();
  }
}

size_t SelectBestReconstructionIndex(const ReconstructionManager& manager) {
  size_t best_idx = 0;
  size_t best_num_reg_images = 0;
  size_t best_num_points3D = 0;
  for (size_t idx = 0; idx < manager.Size(); ++idx) {
    const auto reconstruction = manager.Get(idx);
    const size_t num_reg_images = reconstruction->NumRegImages();
    const size_t num_points3D = reconstruction->NumPoints3D();
    if (idx == 0 || num_reg_images > best_num_reg_images ||
        (num_reg_images == best_num_reg_images &&
         num_points3D > best_num_points3D)) {
      best_idx = idx;
      best_num_reg_images = num_reg_images;
      best_num_points3D = num_points3D;
    }
  }
  return best_idx;
}

void WriteReconstructionTrajectoryCSV(const Reconstruction& reconstruction,
                                      const std::filesystem::path& csv_path) {
  std::ofstream file(csv_path);
  file << "image_id,image_name,cx,cy,cz,qw,qx,qy,qz\n";
  std::vector<image_t> image_ids = reconstruction.RegImageIds();
  std::sort(image_ids.begin(), image_ids.end());
  for (const image_t image_id : image_ids) {
    const auto& image = reconstruction.Image(image_id);
    const auto cam_from_world = image.CamFromWorld();
    const auto center = image.ProjectionCenter();
    const auto q = cam_from_world.rotation();
    file << image_id << ',' << EscapeCSVField(image.Name()) << ','
         << std::setprecision(17) << center.x() << ',' << center.y() << ','
         << center.z() << ',' << q.w() << ',' << q.x() << ',' << q.y() << ','
         << q.z() << '\n';
  }
}

ReconstructionComparisonSummary BuildReconstructionComparisonSummary(
    const std::string& method,
    const bool tensor_tt_enabled,
    const std::filesystem::path& workspace_path,
    const ReconstructionManager& manager,
    const double preprocessing_runtime_sec,
    const double method_runtime_sec) {
  ReconstructionComparisonSummary summary;
  summary.method = method;
  summary.tensor_tt_enabled = tensor_tt_enabled;
  summary.preprocessing_runtime_sec = preprocessing_runtime_sec;
  summary.method_runtime_sec = method_runtime_sec;
  summary.total_runtime_sec = preprocessing_runtime_sec + method_runtime_sec;
  summary.num_models = manager.Size();
  summary.workspace_path = workspace_path.generic_string();

  if (manager.Size() == 0) {
    return summary;
  }

  const size_t best_idx = SelectBestReconstructionIndex(manager);
  const auto reconstruction = manager.Get(best_idx);
  summary.best_model_idx = best_idx;
  summary.num_reg_images = reconstruction->NumRegImages();
  summary.num_points3D = reconstruction->NumPoints3D();
  summary.num_observations = reconstruction->ComputeNumObservations();
  summary.mean_track_length = reconstruction->ComputeMeanTrackLength();
  summary.mean_observations_per_reg_image =
      reconstruction->ComputeMeanObservationsPerRegImage();
  summary.mean_reprojection_error =
      reconstruction->ComputeMeanReprojectionError();
  summary.sparse_model_path =
      (workspace_path / "sparse" / std::to_string(best_idx)).generic_string();

  const auto trajectory_path = workspace_path / "trajectory_best.csv";
  WriteReconstructionTrajectoryCSV(*reconstruction, trajectory_path);
  summary.trajectory_csv_path = trajectory_path.generic_string();
  return summary;
}

void WriteReconstructionComparisonCSV(
    const std::filesystem::path& csv_path,
    const std::vector<ReconstructionComparisonSummary>& summaries) {
  std::ofstream file(csv_path);
  file << "method,tensor_tt_enabled,preprocessing_runtime_sec,method_runtime_sec,total_runtime_sec,num_models,best_model_idx,num_reg_images,num_points3D,num_observations,mean_track_length,mean_observations_per_reg_image,mean_reprojection_error,workspace_path,sparse_model_path,trajectory_csv_path\n";
  for (const auto& summary : summaries) {
    file << EscapeCSVField(summary.method) << ','
         << (summary.tensor_tt_enabled ? 1 : 0) << ','
         << std::setprecision(17) << summary.preprocessing_runtime_sec << ','
         << summary.method_runtime_sec << ',' << summary.total_runtime_sec
         << ',' << summary.num_models << ',' << summary.best_model_idx << ','
         << summary.num_reg_images << ',' << summary.num_points3D << ','
         << summary.num_observations << ',' << summary.mean_track_length << ','
         << summary.mean_observations_per_reg_image << ','
         << summary.mean_reprojection_error << ','
         << EscapeCSVField(summary.workspace_path) << ','
         << EscapeCSVField(summary.sparse_model_path) << ','
         << EscapeCSVField(summary.trajectory_csv_path) << '\n';
  }
}

void PrepareComparisonWorkspace(const std::filesystem::path& workspace_path) {
  CreateDirIfNotExists(workspace_path, true);
  std::filesystem::remove_all(workspace_path / "sparse");
  std::filesystem::remove_all(workspace_path / "dense");
  if (ExistsFile(workspace_path / "database.db")) {
    std::filesystem::remove(workspace_path / "database.db");
  }
}

void CopyDatabaseToWorkspace(const std::filesystem::path& database_path,
                             const std::filesystem::path& workspace_path) {
  CreateDirIfNotExists(workspace_path, true);
  const auto dst_database_path = workspace_path / "database.db";
  if (ExistsFile(dst_database_path)) {
    std::filesystem::remove(dst_database_path);
  }
  FileCopy(database_path, dst_database_path, FileCopyType::COPY);
}

int RunAutomaticReconstructor(int argc, char** argv) {
  AutomaticReconstructionCLIInputs inputs;
  OptionManager options;
  AddAutomaticReconstructionCLIOptions(&options, &inputs);
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }
  FinalizeAutomaticReconstructionCLIInputs(&inputs);

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  std::unique_ptr<QApplication> app;
  QApplication* app_raw = nullptr;
  AutomaticReconstructionController controller(inputs.reconstruction_options,
                                               reconstruction_manager);
  RunAutomaticControllerWithOptionalOpenGL(argc, argv, &controller, &app_raw);
  app.reset(app_raw);
  return EXIT_SUCCESS;
}

int RunAutomaticReconstructorCompare(int argc, char** argv) {
  AutomaticReconstructionCLIInputs inputs;
  std::filesystem::path comparison_output_path;
  std::filesystem::path comparison_database_path;
  bool reuse_preprocessing = true;

  OptionManager options;
  AddAutomaticReconstructionCLIOptions(&options, &inputs);
  options.AddDefaultOption("comparison_output_path", &comparison_output_path);
  options.AddDefaultOption("comparison_database_path", &comparison_database_path);
  options.AddDefaultOption("comparison_reuse_preprocessing", &reuse_preprocessing);
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }
  FinalizeAutomaticReconstructionCLIInputs(&inputs);

  const auto comparison_root = comparison_output_path.empty()
                                   ? inputs.reconstruction_options.workspace_path /
                                         "tensor_tt_compare"
                                   : comparison_output_path;
  const auto shared_workspace = comparison_root / "shared_preprocess";
  const auto original_workspace = comparison_root / "original";
  const auto tensor_workspace = comparison_root / "tensor_tt";
  const auto summary_csv_path = comparison_root / "tensor_tt_compare_summary.csv";
  CreateDirIfNotExists(comparison_root, true);

  std::unique_ptr<QApplication> app;
  QApplication* app_raw = nullptr;
  double preprocessing_runtime_sec = 0.0;
  std::filesystem::path source_database_path;

  if (!comparison_database_path.empty()) {
    THROW_CHECK_FILE_EXISTS(comparison_database_path);
    source_database_path = comparison_database_path;
  } else if (!inputs.reconstruction_options.extraction &&
             !inputs.reconstruction_options.matching) {
    source_database_path =
        inputs.reconstruction_options.workspace_path / "database.db";
    THROW_CHECK_FILE_EXISTS(source_database_path);
  } else if (reuse_preprocessing) {
    PrepareComparisonWorkspace(shared_workspace);
    AutomaticReconstructionController::Options preprocess_options =
        inputs.reconstruction_options;
    preprocess_options.workspace_path = shared_workspace;
    preprocess_options.tensor_tt.enabled = false;
    preprocess_options.sparse = false;
    preprocess_options.dense = false;

    auto preprocess_manager = std::make_shared<ReconstructionManager>();
    Timer preprocess_timer;
    preprocess_timer.Start();
    AutomaticReconstructionController preprocess_controller(preprocess_options,
                                                            preprocess_manager);
    RunAutomaticControllerWithOptionalOpenGL(
        argc, argv, &preprocess_controller, &app_raw);
    preprocess_timer.Pause();
    preprocessing_runtime_sec = preprocess_timer.ElapsedSeconds();
    source_database_path = shared_workspace / "database.db";
    THROW_CHECK_FILE_EXISTS(source_database_path);
  }
  app.reset(app_raw);

  std::vector<ReconstructionComparisonSummary> summaries;

  auto run_method = [&](const std::string& method_name,
                        const bool tensor_enabled,
                        const std::filesystem::path& workspace_path) {
    PrepareComparisonWorkspace(workspace_path);
    AutomaticReconstructionController::Options method_options =
        inputs.reconstruction_options;
    method_options.workspace_path = workspace_path;
    method_options.tensor_tt.enabled = tensor_enabled;

    if (!source_database_path.empty()) {
      CopyDatabaseToWorkspace(source_database_path, workspace_path);
      method_options.extraction = false;
      method_options.matching = false;
    }

    auto method_manager = std::make_shared<ReconstructionManager>();
    Timer method_timer;
    method_timer.Start();
    QApplication* local_app = app.get();
    AutomaticReconstructionController method_controller(method_options,
                                                        method_manager);
    RunAutomaticControllerWithOptionalOpenGL(
        argc, argv, &method_controller, &local_app);
    if (app.get() == nullptr && local_app != nullptr) {
      app.reset(local_app);
    }
    method_timer.Pause();
    return BuildReconstructionComparisonSummary(method_name,
                                                tensor_enabled,
                                                workspace_path,
                                                *method_manager,
                                                preprocessing_runtime_sec,
                                                method_timer.ElapsedSeconds());
  };

  summaries.push_back(run_method("COLMAP-Original", false, original_workspace));
  summaries.push_back(run_method("COLMAP-Tensor-TT", true, tensor_workspace));
  WriteReconstructionComparisonCSV(summary_csv_path, summaries);

  LOG(INFO) << "Wrote Tensor-TT comparison summary to "
            << summary_csv_path.generic_string();
  return EXIT_SUCCESS;
}

int RunBundleAdjuster(int argc, char** argv) {
  std::filesystem::path input_path;
  std::filesystem::path output_path;

  OptionManager options;
  options.AddRequiredOption("input_path", &input_path);
  options.AddRequiredOption("output_path", &output_path);
  options.AddBundleAdjustmentOptions();
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  if (!ExistsDir(input_path)) {
    LOG(ERROR) << "`input_path` is not a directory";
    return EXIT_FAILURE;
  }

  if (!ExistsDir(output_path)) {
    LOG(ERROR) << "`output_path` is not a directory";
    return EXIT_FAILURE;
  }

  auto reconstruction = std::make_shared<Reconstruction>();
  reconstruction->Read(input_path);

  BundleAdjustmentController ba_controller(options, reconstruction);
  ba_controller.Run();

  reconstruction->Write(output_path);

  return EXIT_SUCCESS;
}

int RunColorExtractor(int argc, char** argv) {
  std::filesystem::path input_path;
  std::filesystem::path output_path;

  OptionManager options;
  options.AddImageOptions();
  options.AddDefaultOption("input_path", &input_path);
  options.AddRequiredOption("output_path", &output_path);
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  Reconstruction reconstruction;
  reconstruction.Read(input_path);
  reconstruction.ExtractColorsForAllImages(*options.image_path);
  reconstruction.Write(output_path);

  return EXIT_SUCCESS;
}

bool RunIncrementalMapperImpl(
    const std::filesystem::path& database_path,
    const std::filesystem::path& image_path,
    const std::filesystem::path& output_path,
    const std::shared_ptr<IncrementalPipelineOptions>& mapper_options,
    std::shared_ptr<ReconstructionManager>& reconstruction_manager,
    std::function<void()> initial_image_pair_callback,
    std::function<void()> next_image_callback) {
  // If fix_existing_frames is enabled, we store the initial positions of
  // existing images in order to transform them back to the original coordinate
  // frame, as the reconstruction is normalized multiple times for numerical
  // stability.
  std::vector<Eigen::Vector3d> orig_fixed_image_positions;
  std::vector<image_t> fixed_image_ids;
  const bool exists_input_reconstruction = reconstruction_manager->Size() > 0;
  if (mapper_options->fix_existing_frames && exists_input_reconstruction) {
    std::tie(fixed_image_ids, orig_fixed_image_positions) =
        ExtractExistingImages(*reconstruction_manager->Get(0));
  }

  mapper_options->image_path = image_path;

  auto database = Database::Open(database_path);

  IncrementalPipeline mapper(mapper_options, database, reconstruction_manager);

  // In case a new reconstruction is started, write results of individual sub-
  // models to as their reconstruction finishes instead of writing all results
  // after all reconstructions finished.
  size_t prev_num_reconstructions = 0;
  if (!exists_input_reconstruction) {
    mapper.AddCallback(IncrementalPipeline::LAST_IMAGE_REG_CALLBACK, [&]() {
      // If the number of reconstructions has not changed, the last model
      // was discarded for some reason.
      if (reconstruction_manager->Size() > prev_num_reconstructions) {
        const auto reconstruction_path =
            output_path / std::to_string(prev_num_reconstructions);
        CreateDirIfNotExists(reconstruction_path);
        reconstruction_manager->Get(prev_num_reconstructions)
            ->Write(reconstruction_path);
        prev_num_reconstructions = reconstruction_manager->Size();
      }
    });
  }

  if (initial_image_pair_callback) {
    mapper.AddCallback(IncrementalPipeline::INITIAL_IMAGE_PAIR_REG_CALLBACK,
                       std::move(initial_image_pair_callback));
  }

  if (next_image_callback) {
    mapper.AddCallback(IncrementalPipeline::NEXT_IMAGE_REG_CALLBACK,
                       std::move(next_image_callback));
  }

  mapper.Run();

  if (reconstruction_manager->Size() == 0) {
    LOG(ERROR) << "Failed to create any sparse model";
    return false;
  }

  // In case the reconstruction is continued from an existing reconstruction, do
  // not create sub-folders but directly write the results.
  if (exists_input_reconstruction) {
    const auto& reconstruction = reconstruction_manager->Get(0);

    // Transform the final reconstruction back to the original coordinate frame.
    if (mapper_options->fix_existing_frames) {
      if (fixed_image_ids.size() < 3) {
        LOG(WARNING) << "Too few images to transform the reconstruction.";
      } else {
        std::vector<Eigen::Vector3d> new_fixed_image_positions;
        new_fixed_image_positions.reserve(fixed_image_ids.size());
        for (const image_t image_id : fixed_image_ids) {
          new_fixed_image_positions.push_back(
              reconstruction->Image(image_id).ProjectionCenter());
        }
        Sim3d orig_from_new;
        if (EstimateSim3d(new_fixed_image_positions,
                          orig_fixed_image_positions,
                          orig_from_new)) {
          reconstruction->Transform(orig_from_new);
        } else {
          LOG(WARNING) << "Failed to transform the reconstruction back "
                          "to the input coordinate frame.";
        }
      }
    }

    reconstruction->Write(output_path);
  }

  return true;
}

int RunMapper(int argc, char** argv) {
  std::filesystem::path input_path;
  std::filesystem::path output_path;

  OptionManager options;
  options.AddDatabaseOptions();
  options.AddImageOptions();
  options.AddDefaultOption("input_path", &input_path);
  options.AddRequiredOption("output_path", &output_path);
  options.AddMapperOptions();
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  if (!ExistsDir(output_path)) {
    LOG(ERROR) << "`output_path` is not a directory.";
    return EXIT_FAILURE;
  }

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  if (!input_path.empty()) {
    if (!ExistsDir(input_path)) {
      LOG(ERROR) << "`input_path` is not a directory.";
      return EXIT_FAILURE;
    }
    reconstruction_manager->Read(input_path);
  }

  if (!RunIncrementalMapperImpl(*options.database_path,
                                *options.image_path,
                                output_path,
                                options.mapper,
                                reconstruction_manager)) {
    return EXIT_FAILURE;
  }

  if (input_path.empty()) {
    for (size_t i = 0; i < reconstruction_manager->Size(); ++i) {
      const auto reconstruction_path = output_path / std::to_string(i);
      options.Write(reconstruction_path / "project.ini");
    }
  }

  return EXIT_SUCCESS;
}

bool RunGlobalMapperImpl(
    const std::filesystem::path& database_path,
    const std::filesystem::path& image_path,
    const std::filesystem::path& output_path,
    const std::shared_ptr<GlobalPipelineOptions>& mapper_options,
    std::shared_ptr<ReconstructionManager>& reconstruction_manager) {
  GlobalPipelineOptions options = *mapper_options;
  options.image_path = image_path;

  GlobalPipeline global_mapper(std::move(options),
                               Database::Open(database_path),
                               reconstruction_manager);
  global_mapper.Run();

  if (reconstruction_manager->Size() == 0) {
    LOG(ERROR) << "Failed to create sparse model";
    return false;
  }

  reconstruction_manager->Write(output_path);
  return true;
}

int RunGlobalMapper(int argc, char** argv) {
  std::filesystem::path output_path;

  OptionManager options;
  options.AddDatabaseOptions();
  options.AddImageOptions();
  options.AddRequiredOption("output_path", &output_path);
  options.AddGlobalMapperOptions();
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  if (!ExistsDir(output_path)) {
    LOG(ERROR) << "`output_path` is not a directory.";
    return EXIT_FAILURE;
  }

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  if (!RunGlobalMapperImpl(*options.database_path,
                           *options.image_path,
                           output_path,
                           options.global_mapper,
                           reconstruction_manager)) {
    return EXIT_FAILURE;
  }

  options.Write(output_path / "project.ini");
  return EXIT_SUCCESS;
}

int RunHierarchicalMapper(int argc, char** argv) {
  HierarchicalPipeline::Options mapper_options;
  std::filesystem::path output_path;

  OptionManager options;
  options.AddDatabaseOptions();
  options.AddRequiredOption("image_path", &mapper_options.image_path);
  options.AddRequiredOption("output_path", &output_path);
  options.AddDefaultOption("num_workers", &mapper_options.num_workers);
  options.AddDefaultOption("image_overlap",
                           &mapper_options.clustering_options.image_overlap);
  options.AddDefaultOption(
      "leaf_max_num_images",
      &mapper_options.clustering_options.leaf_max_num_images);
  options.AddMapperOptions();
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  if (!ExistsDir(output_path)) {
    LOG(ERROR) << "`output_path` is not a directory.";
    return EXIT_FAILURE;
  }

  mapper_options.incremental_options = *options.mapper;
  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  HierarchicalPipeline hierarchical_mapper(
      mapper_options,
      Database::Open(*options.database_path),
      reconstruction_manager);
  hierarchical_mapper.Run();

  if (reconstruction_manager->Size() == 0) {
    LOG(ERROR) << "failed to create sparse model";
    return EXIT_FAILURE;
  }

  reconstruction_manager->Write(output_path);
  options.Write(output_path / "project.ini");

  return EXIT_SUCCESS;
}

int RunPosePriorMapper(int argc, char** argv) {
  std::filesystem::path input_path;
  std::filesystem::path output_path;

  bool overwrite_priors_covariance = false;
  double prior_position_std_x = 1.;
  double prior_position_std_y = 1.;
  double prior_position_std_z = 1.;

  OptionManager options;
  options.AddDatabaseOptions();
  options.AddImageOptions();
  options.AddDefaultOption("input_path", &input_path);
  options.AddRequiredOption("output_path", &output_path);
  options.AddMapperOptions();

  options.mapper->use_prior_position = true;

  options.AddDefaultOption(
      "overwrite_priors_covariance",
      &overwrite_priors_covariance,
      "Priors covariance read from database. If true, overwrite the priors "
      "covariance using the follwoing prior_position_std_... options");
  options.AddDefaultOption("prior_position_std_x", &prior_position_std_x);
  options.AddDefaultOption("prior_position_std_y", &prior_position_std_y);
  options.AddDefaultOption("prior_position_std_z", &prior_position_std_z);
  options.AddDefaultOption("use_robust_loss_on_prior_position",
                           &options.mapper->use_robust_loss_on_prior_position);
  options.AddDefaultOption("prior_position_loss_scale",
                           &options.mapper->prior_position_loss_scale);
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  if (!ExistsDir(output_path)) {
    LOG(ERROR) << "`output_path` is not a directory.";
    return EXIT_FAILURE;
  }

  if (overwrite_priors_covariance) {
    const Eigen::Matrix3d covariance =
        Eigen::Vector3d(
            prior_position_std_x, prior_position_std_y, prior_position_std_z)
            .cwiseAbs2()
            .asDiagonal();
    UpdateDatabasePosePriorsCovariance(*options.database_path, covariance);
  }

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  if (input_path != "") {
    if (!ExistsDir(input_path)) {
      LOG(ERROR) << "`input_path` is not a directory.";
      return EXIT_FAILURE;
    }
    reconstruction_manager->Read(input_path);
  }

  if (!RunIncrementalMapperImpl(*options.database_path,
                                *options.image_path,
                                output_path,
                                options.mapper,
                                reconstruction_manager)) {
    return EXIT_FAILURE;
  }

  if (input_path.empty()) {
    for (size_t i = 0; i < reconstruction_manager->Size(); ++i) {
      const auto reconstruction_path = output_path / std::to_string(i);
      options.Write(reconstruction_path / "project.ini");
    }
  }

  return EXIT_SUCCESS;
}

int RunPointFiltering(int argc, char** argv) {
  std::filesystem::path input_path;
  std::filesystem::path output_path;

  int min_track_len = 2;
  double max_reproj_error = 4.0;
  double min_tri_angle = 1.5;

  OptionManager options;
  options.AddRequiredOption("input_path", &input_path);
  options.AddRequiredOption("output_path", &output_path);
  options.AddDefaultOption("min_track_len", &min_track_len);
  options.AddDefaultOption("max_reproj_error", &max_reproj_error);
  options.AddDefaultOption("min_tri_angle", &min_tri_angle);
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  Reconstruction reconstruction;
  reconstruction.Read(input_path);

  ObservationManager obs_manager(reconstruction);
  size_t num_filtered =
      obs_manager.FilterAllPoints3D(max_reproj_error, min_tri_angle);
  num_filtered += obs_manager.FilterPoints3DWithShortTracks(min_track_len);

  LOG(INFO) << "Filtered observations: " << num_filtered;

  reconstruction.Write(output_path);

  return EXIT_SUCCESS;
}

int RunPointTriangulator(int argc, char** argv) {
  std::filesystem::path input_path;
  std::filesystem::path output_path;
  bool clear_points = true;
  bool refine_intrinsics = false;

  OptionManager options;
  options.AddDatabaseOptions();
  options.AddImageOptions();
  options.AddRequiredOption("input_path", &input_path);
  options.AddRequiredOption("output_path", &output_path);
  options.AddDefaultOption(
      "clear_points",
      &clear_points,
      "Whether to clear all existing points and observations and recompute "
      "the image_ids based on matching filenames between the model and the "
      "database");
  options.AddDefaultOption("refine_intrinsics",
                           &refine_intrinsics,
                           "Whether to refine the intrinsics of the cameras "
                           "(fixing the principal point)");
  options.AddMapperOptions();
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  if (!ExistsDir(input_path)) {
    LOG(ERROR) << "`input_path` is not a directory";
    return EXIT_FAILURE;
  }

  if (!ExistsDir(output_path)) {
    LOG(ERROR) << "`output_path` is not a directory";
    return EXIT_FAILURE;
  }

  LOG_HEADING1("Loading model");

  auto reconstruction = std::make_shared<Reconstruction>();
  reconstruction->Read(input_path);

  RunPointTriangulatorImpl(reconstruction,
                           *options.database_path,
                           *options.image_path,
                           output_path,
                           *options.mapper,
                           clear_points,
                           refine_intrinsics);
  return EXIT_SUCCESS;
}

void RunPointTriangulatorImpl(
    const std::shared_ptr<Reconstruction>& reconstruction,
    const std::filesystem::path& database_path,
    const std::filesystem::path& image_path,
    const std::filesystem::path& output_path,
    const IncrementalPipelineOptions& options,
    const bool clear_points,
    const bool refine_intrinsics) {
  THROW_CHECK_GE(reconstruction->NumRegImages(), 2)
      << "Need at least two images for triangulation";
  if (clear_points) {
    reconstruction->DeleteAllPoints2DAndPoints3D();
    reconstruction->TranscribeImageIdsToDatabase(
        *Database::Open(database_path));
  }

  auto custom_options = std::make_shared<IncrementalPipelineOptions>(options);
  custom_options->image_path = image_path;
  custom_options->load_all_images = true;
  custom_options->fix_existing_frames = true;
  custom_options->ba_refine_focal_length = refine_intrinsics;
  custom_options->ba_refine_principal_point = false;
  custom_options->ba_refine_extra_params = refine_intrinsics;

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  IncrementalPipeline mapper(
      custom_options, Database::Open(database_path), reconstruction_manager);
  mapper.TriangulateReconstruction(reconstruction);
  reconstruction->Write(output_path);
}

int RunRotationAverager(int argc, char** argv) {
  std::filesystem::path output_path;
  std::filesystem::path image_list_path;

  RotationAveragingPipelineOptions controller_options;

  OptionManager options;
  options.AddDatabaseOptions();
  options.AddRequiredOption("output_path", &output_path);
  options.AddDefaultOption("image_list_path", &image_list_path);
  options.AddDefaultOption("min_num_matches",
                           &controller_options.min_num_matches);
  options.AddDefaultOption("ignore_watermarks",
                           &controller_options.ignore_watermarks);
  options.AddDefaultOption("num_threads", &controller_options.num_threads);
  options.AddDefaultOption("random_seed", &controller_options.random_seed);
  options.AddDefaultOption("use_gravity",
                           &controller_options.rotation_estimation.use_gravity);
  options.AddDefaultOption(
      "use_stratified", &controller_options.rotation_estimation.use_stratified);
  options.AddDefaultOption("refine_gravity",
                           &controller_options.refine_gravity);
  options.AddGravityRefinerOptions();
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  controller_options.gravity_refiner = *options.gravity_refiner;

  if (!image_list_path.empty()) {
    controller_options.image_names = ReadTextFileLines(image_list_path);
  }

  if (!ExistsDir(output_path)) {
    LOG(ERROR) << "`output_path` is not a directory";
    return EXIT_FAILURE;
  }

  auto database = Database::Open(*options.database_path);
  auto reconstruction = std::make_shared<Reconstruction>();

  RotationAveragingPipeline controller(
      controller_options, std::move(database), reconstruction);
  controller.Run();

  if (reconstruction->NumRegFrames() == 0) {
    LOG(ERROR) << "No frames registered";
    return EXIT_FAILURE;
  }

  LOG(INFO) << "Writing reconstruction to " << output_path;
  reconstruction->Write(output_path);

  return EXIT_SUCCESS;
}

int RunViewGraphCalibrator(int argc, char** argv) {
  ViewGraphCalibrationOptions calibration_options;

  OptionManager options;
  options.AddDatabaseOptions();
  options.AddDefaultOption(
      "cross_validate_prior_focal_lengths",
      &calibration_options.cross_validate_prior_focal_lengths,
      "Cross-validate prior focal lengths");
  options.AddDefaultOption(
      "min_calibrated_pair_ratio",
      &calibration_options.min_calibrated_pair_ratio,
      "Minimum ratio of calibrated pairs for cross-validation");
  options.AddDefaultOption("reestimate_relative_pose",
                           &calibration_options.reestimate_relative_pose,
                           "Re-estimate relative poses after calibration");
  options.AddDefaultOption("min_focal_length_ratio",
                           &calibration_options.min_focal_length_ratio,
                           "Minimum ratio of estimated to prior focal length");
  options.AddDefaultOption("max_focal_length_ratio",
                           &calibration_options.max_focal_length_ratio,
                           "Maximum ratio of estimated to prior focal length");
  options.AddDefaultOption("max_calibration_error",
                           &calibration_options.max_calibration_error,
                           "Maximum calibration error for an image pair");
  options.AddDefaultOption("relpose_max_error",
                           &calibration_options.relpose_max_error,
                           "Maximum error for relative pose re-estimation");
  options.AddDefaultOption("relpose_min_num_inliers",
                           &calibration_options.relpose_min_num_inliers,
                           "Minimum inliers for relative pose re-estimation");
  options.AddDefaultOption(
      "relpose_min_inlier_ratio",
      &calibration_options.relpose_min_inlier_ratio,
      "Minimum inlier ratio for relative pose re-estimation");
  if (!options.Parse(argc, argv)) {
    return EXIT_FAILURE;
  }

  auto database = Database::Open(*options.database_path);

  if (!CalibrateViewGraph(calibration_options, database.get())) {
    LOG(ERROR) << "View graph calibration failed";
    return EXIT_FAILURE;
  }

  LOG(INFO) << "View graph calibration completed successfully";
  return EXIT_SUCCESS;
}

}  // namespace colmap
