// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/ui/bundle_adjustment_widget.h"

#include "colmap/controllers/bundle_adjustment.h"
#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/estimators/bundle_adjustment_caspar.h"
#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/estimators/bundle_adjustment_cunls.h"
#include "colmap/ui/main_window.h"
#include "colmap/util/controller_thread.h"

#include <array>

namespace colmap {

BundleAdjustmentWidget::BundleAdjustmentWidget(MainWindow* main_window,
                                               OptionManager* options)
    : OptionsWidget(main_window),
      main_window_(main_window),
      options_(options),
      reconstruction_(nullptr),
      thread_control_widget_(new ThreadControlWidget(this)) {
  setWindowFlags(Qt::Dialog);
  setWindowModality(Qt::ApplicationModal);
  setWindowTitle("Bundle adjustment");

  AddOptionInt(
      &options->bundle_adjustment->ceres->solver_options.max_num_iterations,
      "max_num_iterations");
  AddOptionInt(&options->bundle_adjustment->ceres->solver_options
                    .max_linear_solver_iterations,
               "max_linear_solver_iterations");

  AddOptionDoubleLog(
      &options->bundle_adjustment->ceres->solver_options.function_tolerance,
      "function_tolerance [10eX]",
      -1000,
      1000);
  AddOptionDoubleLog(
      &options->bundle_adjustment->ceres->solver_options.gradient_tolerance,
      "gradient_tolerance [10eX]",
      -1000,
      1000);
  AddOptionDoubleLog(
      &options->bundle_adjustment->ceres->solver_options.parameter_tolerance,
      "parameter_tolerance [10eX]",
      -1000,
      1000);
  AddOptionDoubleLog(&options->bundle_adjustment->ceres->solver_options
                          .max_trust_region_radius,
                     "max_trust_region_radius [10eX]",
                     -1000,
                     1000);

  AddOptionBool(&options->bundle_adjustment->refine_focal_length,
                "refine_focal_length");
  AddOptionBool(&options->bundle_adjustment->refine_principal_point,
                "refine_principal_point");
  AddOptionBool(&options->bundle_adjustment->refine_extra_params,
                "refine_extra_params");
  AddOptionEnum(&options->bundle_adjustment->camera_bounds.mode,
                "bound_camera_params",
                CameraParamBoundsModeStrings());
  AddOptionDouble(&options->bundle_adjustment->camera_prior.extra_params_weight,
                  "extra_params_prior_weight",
                  0.0,
                  1e7,
                  0.1,
                  4);
  AddOptionBool(&options->bundle_adjustment->refine_rig_from_world,
                "refine_rig_from_world");
  AddOptionBool(&options->bundle_adjustment->refine_sensor_from_rig,
                "refine_sensor_from_rig");
  AddOptionBool(&options->bundle_adjustment->refine_points3D,
                "refine_points3D");

  AddSection("Priors");
  AddOptionBool(&options->bundle_adjustment->pose_prior.use_position,
                "use_prior_position");
  AddOptionBool(
      &options->bundle_adjustment->pose_prior.overwrite_position_covariance,
      "overwrite_prior_position_covariance");
  for (int i = 0; i < 3; ++i) {
    AddOptionDouble(&options->bundle_adjustment->pose_prior.position_stddev[i],
                    std::string("prior_position_stddev_") + "xyz"[i] + " [m]",
                    1e-3,
                    1e7,
                    0.01,
                    3);
  }
  AddOptionEnum(
      &options->bundle_adjustment->ceres->prior_position_loss_function_type,
      "prior_position_loss_function",
      CeresLossFunctionTypeStrings());
  AddOptionDouble(&options->bundle_adjustment->ceres->prior_position_loss_scale,
                  "prior_position_loss_scale",
                  1e-3,
                  1e7,
                  0.01,
                  3);

#ifdef COLMAP_CUNLS_ENABLED
  AddOptionEnum(
      &options->bundle_adjustment->cunls->prior_position_loss_function_type,
      "prior_position_loss_function",
      CeresLossFunctionTypeStrings());
  AddOptionDouble(&options->bundle_adjustment->cunls->prior_position_loss_scale,
                  "prior_position_loss_scale",
                  1e-3,
                  1e7,
                  0.01,
                  3);
#endif

#if defined(CASPAR_ENABLED) || defined(COLMAP_CUNLS_ENABLED)
  AddSection("Bundle Adjustment Backend");
  backend_combo_ = new QComboBox(this);
  backend_combo_->addItem("CERES",
                          static_cast<int>(BundleAdjustmentBackend::CERES));
#ifdef CASPAR_ENABLED
  backend_combo_->addItem("CASPAR",
                          static_cast<int>(BundleAdjustmentBackend::CASPAR));
#endif
#ifdef COLMAP_CUNLS_ENABLED
  backend_combo_->addItem("CUNLS",
                          static_cast<int>(BundleAdjustmentBackend::CUNLS));
#endif
  const int initial_idx = backend_combo_->findData(
      static_cast<int>(options->bundle_adjustment->backend));
  backend_combo_->setCurrentIndex(initial_idx >= 0 ? initial_idx : 0);
  AddWidgetRow("backend", backend_combo_);

#ifdef CASPAR_ENABLED
  AddSection("Caspar Options");
  AddOptionText(&options->bundle_adjustment->caspar->gpu_index,
                "gpu_index (-1 = auto)");
#endif
#ifdef COLMAP_CUNLS_ENABLED
  AddSection("cuNLS Options");
  AddOptionText(&options->bundle_adjustment->cunls->gpu_index,
                "gpu_index (-1 = auto)");
  AddOptionInt(&options->bundle_adjustment->cunls->max_num_iterations,
               "max_num_iterations",
               1);
#endif

  const auto update_backend_options = [this, options](int idx) {
    const auto backend = static_cast<BundleAdjustmentBackend>(
        backend_combo_->itemData(idx).toInt());
    options->bundle_adjustment->backend = backend;
    auto& ceres = *options->bundle_adjustment->ceres;
    for (void* option : std::array<void*, 8>{
             &ceres.solver_options.max_num_iterations,
             &ceres.solver_options.max_linear_solver_iterations,
             &ceres.solver_options.function_tolerance,
             &ceres.solver_options.gradient_tolerance,
             &ceres.solver_options.parameter_tolerance,
             &ceres.solver_options.max_trust_region_radius,
             &ceres.prior_position_loss_function_type,
             &ceres.prior_position_loss_scale}) {
      if (backend == BundleAdjustmentBackend::CERES) {
        ShowOption(option);
      } else {
        HideOption(option);
      }
    }
#ifdef CASPAR_ENABLED
    if (backend == BundleAdjustmentBackend::CASPAR) {
      ShowOption(&options->bundle_adjustment->caspar->gpu_index);
    } else {
      HideOption(&options->bundle_adjustment->caspar->gpu_index);
    }
#endif
#ifdef COLMAP_CUNLS_ENABLED
    if (backend == BundleAdjustmentBackend::CUNLS) {
      ShowOption(&options->bundle_adjustment->cunls->gpu_index);
      ShowOption(&options->bundle_adjustment->cunls->max_num_iterations);
      ShowOption(&options->bundle_adjustment->cunls
                      ->prior_position_loss_function_type);
      ShowOption(&options->bundle_adjustment->cunls->prior_position_loss_scale);
    } else {
      HideOption(&options->bundle_adjustment->cunls->gpu_index);
      HideOption(&options->bundle_adjustment->cunls->max_num_iterations);
      HideOption(&options->bundle_adjustment->cunls
                      ->prior_position_loss_function_type);
      HideOption(&options->bundle_adjustment->cunls->prior_position_loss_scale);
    }
#endif
  };
  update_backend_options(backend_combo_->currentIndex());
  connect(backend_combo_,
          QOverload<int>::of(&QComboBox::currentIndexChanged),
          update_backend_options);
#endif

  QPushButton* run_button = new QPushButton(tr("Run"), this);
  grid_layout_->addWidget(run_button, grid_layout_->rowCount(), 1);
  connect(
      run_button, &QPushButton::released, this, &BundleAdjustmentWidget::Run);

  render_action_ = new QAction(this);
  connect(render_action_,
          &QAction::triggered,
          this,
          &BundleAdjustmentWidget::Render,
          Qt::QueuedConnection);
}

void BundleAdjustmentWidget::Show(
    std::shared_ptr<Reconstruction> reconstruction) {
  reconstruction_ = std::move(reconstruction);
  if (backend_combo_ != nullptr) {
    int idx = backend_combo_->findData(
        static_cast<int>(options_->bundle_adjustment->backend));
    if (idx < 0) {
      options_->bundle_adjustment->backend = BundleAdjustmentBackend::CERES;
      idx = 0;
    }
    backend_combo_->setCurrentIndex(idx);
  }
  show();
  raise();
}

void BundleAdjustmentWidget::Run() {
  THROW_CHECK_NOTNULL(reconstruction_);

  WriteOptions();

  auto thread = std::make_unique<ControllerThread<BundleAdjustmentController>>(
      std::make_shared<BundleAdjustmentController>(*options_, reconstruction_));
  thread->AddCallback(Thread::FINISHED_CALLBACK,
                      [this]() { render_action_->trigger(); });

  if (!options_->bundle_adjustment->pose_prior.use_position &&
      !reconstruction_->HasMetricScale()) {
    // Normalize scene for numerical stability and
    // to avoid large scale changes in viewer.
    reconstruction_->Normalize();
  }

  thread_control_widget_->StartThread(
      "Bundle adjusting...", true, std::move(thread));
}

void BundleAdjustmentWidget::Render() { main_window_->RenderNow(); }

}  // namespace colmap
