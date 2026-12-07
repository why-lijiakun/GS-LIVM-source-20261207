#pragma once

#include "gs/gs/gaussian.cuh"

namespace rmgs {

inline void InitializeOptimizerIfNeeded(
    GaussianModel& model,
    const gs::param::OptimizationParameters& params) {
  if (model._optimizer) {
    return;
  }
  model.Training_setup(params);
  for (auto& group : model._optimizer->param_groups()) {
    for (auto& parameter : group.params()) {
      parameter.mutable_grad() = torch::zeros_like(parameter);
    }
  }
  model._optimizer->step();
  model._optimizer->zero_grad(true);
}

}  // namespace rmgs
