// Python bindings for custom_attention_host.cu (kernel in custom_attention_kernels.cuh)
#include <torch/extension.h>
#include <optional>
#include <vector>

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mask_loss_fwd(
    const at::Tensor& q, const at::Tensor& h, const at::Tensor& target, const at::Tensor& hit_pad, double logit_scale);

// std::vector<at::Tensor> mask_loss_bwd();

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mask_loss_fwd", &mask_loss_fwd, "mask loss forward");
  // m.def("mask_loss_bwd", &mask_loss_bwd, "mask loss backward");
}
