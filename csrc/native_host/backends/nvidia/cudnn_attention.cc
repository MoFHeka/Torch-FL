// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0

#include "cudnn_attention.h"
#include "copy.h"

#include <ATen/Context.h>
#include <ATen/ExpandUtils.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_strided.h>
#include <ATen/ops/full.h>
#include <ATen/ops/zeros.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/hash.h>
#include <cuda_runtime.h>
#include <cudnn_frontend.h>
#include <flagos.h>
#include <torch/csrc/autograd/custom_function.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace flagos::nvidia {
namespace {

namespace fe = cudnn_frontend;
using PlanKey = std::array<int64_t, 5 * 4 * 2 + 6>;
constexpr size_t kPlanLimit = 4096;

bool DebugAttn() {
  static const bool enabled = (std::getenv("FLAGOS_DEBUG_ATTENTION") != nullptr);
  return enabled;
}

// Coarse power-of-2 buckets keep total unique cuDNN plans to ~5 per (B, H, D)
// across all dynamic ViT image sizes and VQA sequence lengths.
int64_t BucketSeqLen(int64_t s) {
  if (s <= 256) return 256;
  if (s <= 384) return 384;
  if (s <= 512) return 512;
  if (s <= 768) return 768;
  if (s <= 1024) return 1024;
  if (s <= 1536) return 1536;
  if (s <= 2048) return 2048;
  if (s <= 3072) return 3072;
  if (s <= 4096) return 4096;
  return ((s + 1023) / 1024) * 1024;
}

enum Operand : int64_t {
  kQuery = 1,
  kKey,
  kValue,
  kOutput,
  kStats,
  kBias,
  kSeqLenQ,
  kSeqLenKV,
  kGradOutput,
  kGradQuery,
  kGradKey,
  kGradValue,
};

fe::DataType_t ToFeDtype(at::ScalarType dt) {
  return dt == at::kHalf ? fe::DataType_t::HALF : fe::DataType_t::BFLOAT16;
}

bool SupportsTensor(const at::Tensor& tensor, c10::Device device, at::ScalarType dtype) {
  return tensor.device() == device && tensor.layout() == at::kStrided &&
      tensor.scalar_type() == dtype && tensor.dim() == 4 &&
      tensor.numel() > 0 && !tensor.is_neg() && !tensor.has_names();
}

std::vector<int64_t> ContiguousStrides(c10::IntArrayRef sizes) {
  std::vector<int64_t> strides(sizes.size(), 1);
  for (int i = static_cast<int>(sizes.size()) - 2; i >= 0; --i) {
    strides[i] = strides[i + 1] * sizes[i + 1];
  }
  return strides;
}

std::vector<int64_t> DescriptorStridesFrom(c10::IntArrayRef sizes, c10::IntArrayRef raw_strides) {
  std::vector<int64_t> strides(raw_strides.begin(), raw_strides.end());
  for (int dim = 2; dim >= 0; --dim) {
    if (sizes[dim] == 1 && strides[dim] == 0) {
      strides[dim] = strides[dim + 1] * sizes[dim + 1];
    }
  }
  return strides;
}

std::vector<int64_t> DescriptorStrides(const at::Tensor& tensor) {
  return DescriptorStridesFrom(tensor.sizes(), tensor.strides());
}

struct PlanKeyHash {
  size_t operator()(const PlanKey& key) const {
    size_t hash = 0;
    for (const auto value : key) hash = c10::hash_combine(hash, std::hash<int64_t>{}(value));
    return hash;
  }
};

struct AttentionPlan {
  fe::graph::Graph graph;
  int64_t workspace_size = 0;
};

struct DevicePlans {
  DevicePlans() {
    if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) handle = nullptr;
  }
  ~DevicePlans() {
    handle = nullptr;
  }

  std::mutex mu;
  cudnnHandle_t handle = nullptr;
  cudaStream_t stream = nullptr;
  std::shared_ptr<fe::KernelCache> kernel_cache = std::make_shared<fe::KernelCache>();
  std::unordered_map<PlanKey, std::unique_ptr<AttentionPlan>, PlanKeyHash> fwd_plans;
  std::unordered_map<PlanKey, std::unique_ptr<AttentionPlan>, PlanKeyHash> bwd_plans;
  // Cache tiny [B, 1, 1, 1] int32 seq_len tensors so we don't launch at::full every call.
  std::unordered_map<int64_t, at::Tensor> seqlen_cache;
};

// Process-global per-device plan cache shared between main thread (forward)
// and autograd engine worker threads (backward) to prevent duplicate plan builds!
DevicePlans* GetDevicePlans(c10::DeviceIndex device_idx) {
  static auto* map_mu = new std::mutex();
  static auto* devices = new std::unordered_map<c10::DeviceIndex, std::unique_ptr<DevicePlans>>();
  std::lock_guard<std::mutex> lock(*map_mu);
  auto& ptr = (*devices)[device_idx];
  if (!ptr) {
    ptr = std::make_unique<DevicePlans>();
  }
  return ptr->handle ? ptr.get() : nullptr;
}

at::Tensor GetSeqLenTensor(DevicePlans* state, int64_t B, int64_t S, c10::Device device) {
  const int64_t key = (B << 32) | (S & 0xffffffffLL);
  auto it = state->seqlen_cache.find(key);
  if (it != state->seqlen_cache.end()) return it->second;
  auto t = at::full({B, 1, 1, 1}, static_cast<int32_t>(S),
                    at::TensorOptions().dtype(at::kInt).device(device));
  if (state->seqlen_cache.size() < 2048) {
    state->seqlen_cache.emplace(key, t);
  }
  return t;
}

at::Tensor PadSeqDim(const at::Tensor& x, int64_t target_s, cudaStream_t stream) {
  if (x.size(2) == target_s) {
    return x.is_contiguous() ? x : x.contiguous();
  }
  if (auto padded = TryPadSeqDim(x, target_s); padded.defined()) {
    return padded;
  }
  auto out = at::empty({x.size(0), x.size(1), target_s, x.size(3)}, x.options());
  const size_t nbytes = static_cast<size_t>(out.numel()) * out.element_size();
  if (nbytes > 0) {
    cudaMemsetAsync(out.mutable_data_ptr(), 0, nbytes, stream);
  }
  auto head = out.narrow(2, 0, x.size(2));
  if (!TryDeviceCopy(x, head)) {
    head.copy_(x);
  }
  return out;
}

std::unique_ptr<AttentionPlan> BuildForwardPlanImpl(
    cudnnHandle_t handle, const std::shared_ptr<fe::KernelCache>& kernel_cache,
    bool use_dynamic_cache,
    const at::Tensor& query, const at::Tensor& key,
    const at::Tensor& value, const std::vector<int64_t>& out_strides,
    const at::Tensor& bias, bool generate_stats, bool causal, bool use_padding_mask,
    float scale, bool deterministic) {
  auto t0 = std::chrono::steady_clock::now();
  auto plan = std::make_unique<AttentionPlan>();
  auto& graph = plan->graph;
  const auto io_dt = ToFeDtype(query.scalar_type());
  graph.set_io_data_type(io_dt)
       .set_intermediate_data_type(fe::DataType_t::FLOAT)
       .set_compute_data_type(fe::DataType_t::FLOAT);
  if (use_dynamic_cache && kernel_cache) {
    graph.set_dynamic_shape_enabled(true).set_kernel_cache(kernel_cache);
  }
  auto make_t = [&](const at::Tensor& t, int64_t uid) {
    return graph.tensor(fe::graph::Tensor_attributes()
        .set_uid(uid).set_dim(t.sizes().vec()).set_stride(DescriptorStrides(t)));
  };
  const int64_t B = query.size(0), H = query.size(1), Sq = query.size(2);
  auto options = fe::graph::SDPA_attributes()
      .set_is_inference(!generate_stats)
      .set_attn_scale(scale);
  if (bias.defined()) {
    options.set_bias(make_t(bias, kBias));
  } else {
    options.set_causal_mask(causal);
    if (use_padding_mask) {
      auto sl_q = graph.tensor(fe::graph::Tensor_attributes()
          .set_uid(kSeqLenQ).set_data_type(fe::DataType_t::INT32)
          .set_dim({B, 1, 1, 1}).set_stride({1, 1, 1, 1}));
      auto sl_kv = graph.tensor(fe::graph::Tensor_attributes()
          .set_uid(kSeqLenKV).set_data_type(fe::DataType_t::INT32)
          .set_dim({B, 1, 1, 1}).set_stride({1, 1, 1, 1}));
      options.set_padding_mask(true).set_seq_len_q(sl_q).set_seq_len_kv(sl_kv);
    }
  }
  const auto [result, stats] = graph.sdpa(
      make_t(query, kQuery), make_t(key, kKey), make_t(value, kValue), options);
  result->set_uid(kOutput).set_output(true).set_data_type(io_dt)
      .set_dim(query.sizes().vec())
      .set_stride(DescriptorStridesFrom(query.sizes(), out_strides));
  if (generate_stats && stats) {
    stats->set_uid(kStats).set_output(true).set_data_type(fe::DataType_t::FLOAT)
        .set_dim({B, H, Sq, 1}).set_stride({H * Sq, Sq, 1, 1});
  }
  auto st = graph.validate();
  if (!st.is_good()) {
    if (DebugAttn()) std::cerr << "[cudnn_sdpa] fwd validate failed: " << st.get_message() << "\n";
    return nullptr;
  }
  st = graph.build_operation_graph(handle);
  if (!st.is_good()) {
    if (DebugAttn()) std::cerr << "[cudnn_sdpa] fwd build_op_graph failed: " << st.get_message() << "\n";
    return nullptr;
  }
  for (auto mode : {fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK}) {
    if (!graph.create_execution_plans({mode}).is_good()) continue;
    std::vector<fe::NumericalNote_t> notes = {fe::NumericalNote_t::DOWN_CONVERT_INPUTS};
    if (deterministic) notes.push_back(fe::NumericalNote_t::NONDETERMINISTIC);
    graph.deselect_numeric_notes(notes);
    if (graph.check_support(handle).is_good() &&
        graph.build_plans(handle, fe::BuildPlanPolicy_t::HEURISTICS_CHOICE).is_good() &&
        graph.get_workspace_size(plan->workspace_size).is_good()) {
      if (DebugAttn()) {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cerr << "[cudnn_sdpa] BUILT FWD B=" << B << " H=" << H << "/" << key.size(1)
                  << " S=" << Sq << " D=" << query.size(3) << " bias=" << bias.defined()
                  << " pad=" << use_padding_mask << " in " << ms << "ms\n";
      }
      return plan;
    }
  }
  if (DebugAttn()) std::cerr << "[cudnn_sdpa] fwd no plan (dyn=" << use_dynamic_cache << ", pad=" << use_padding_mask << ", det=" << deterministic << ")\n";
  return nullptr;
}

std::unique_ptr<AttentionPlan> BuildForwardPlan(
    cudnnHandle_t handle, const std::shared_ptr<fe::KernelCache>& kernel_cache,
    const at::Tensor& query, const at::Tensor& key,
    const at::Tensor& value, const std::vector<int64_t>& out_strides,
    const at::Tensor& bias, bool generate_stats, bool causal, bool use_padding_mask,
    float scale, bool deterministic) {
  if (false && kernel_cache) {
    if (auto p = BuildForwardPlanImpl(handle, kernel_cache, true, query, key, value, out_strides,
                                      bias, generate_stats, causal, use_padding_mask, scale, deterministic)) {
      return p;
    }
  }
  return BuildForwardPlanImpl(handle, nullptr, false, query, key, value, out_strides,
                              bias, generate_stats, causal, use_padding_mask, scale, deterministic);
}

std::unique_ptr<AttentionPlan> BuildBackwardPlanImpl(
    cudnnHandle_t handle, const std::shared_ptr<fe::KernelCache>& kernel_cache,
    bool use_dynamic_cache,
    const at::Tensor& query, const at::Tensor& key,
    const at::Tensor& value, const std::vector<int64_t>& out_strides,
    const at::Tensor& bias, const std::vector<int64_t>& dq_strides,
    const std::vector<int64_t>& dk_strides, const std::vector<int64_t>& dv_strides,
    bool causal, bool use_padding_mask, float scale, bool deterministic) {
  auto t0 = std::chrono::steady_clock::now();
  auto plan = std::make_unique<AttentionPlan>();
  auto& graph = plan->graph;
  const auto io_dt = ToFeDtype(query.scalar_type());
  graph.set_io_data_type(io_dt)
       .set_intermediate_data_type(fe::DataType_t::FLOAT)
       .set_compute_data_type(fe::DataType_t::FLOAT);
  if (use_dynamic_cache && kernel_cache) {
    graph.set_dynamic_shape_enabled(true).set_kernel_cache(kernel_cache);
  }
  auto make_t = [&](const at::Tensor& t, int64_t uid) {
    return graph.tensor(fe::graph::Tensor_attributes()
        .set_uid(uid).set_dim(t.sizes().vec()).set_stride(DescriptorStrides(t)));
  };
  const int64_t B = query.size(0), H = query.size(1), Sq = query.size(2);
  auto q_t = make_t(query, kQuery);
  auto k_t = make_t(key, kKey);
  auto v_t = make_t(value, kValue);
  auto o_strides = DescriptorStridesFrom(query.sizes(), out_strides);
  auto o_t = graph.tensor(fe::graph::Tensor_attributes()
      .set_uid(kOutput).set_dim(query.sizes().vec()).set_stride(o_strides));
  auto do_t = graph.tensor(fe::graph::Tensor_attributes()
      .set_uid(kGradOutput).set_dim(query.sizes().vec()).set_stride(o_strides));
  auto stats_t = graph.tensor(fe::graph::Tensor_attributes()
      .set_uid(kStats).set_data_type(fe::DataType_t::FLOAT)
      .set_dim({B, H, Sq, 1}).set_stride({H * Sq, Sq, 1, 1}));

  auto bwd_opts = fe::graph::SDPA_backward_attributes()
      .set_attn_scale(scale)
      .set_deterministic_algorithm(deterministic);
  if (bias.defined()) {
    bwd_opts.set_bias(make_t(bias, kBias));
  } else {
    bwd_opts.set_causal_mask(causal);
    if (use_padding_mask) {
      auto sl_q = graph.tensor(fe::graph::Tensor_attributes()
          .set_uid(kSeqLenQ).set_data_type(fe::DataType_t::INT32)
          .set_dim({B, 1, 1, 1}).set_stride({1, 1, 1, 1}));
      auto sl_kv = graph.tensor(fe::graph::Tensor_attributes()
          .set_uid(kSeqLenKV).set_data_type(fe::DataType_t::INT32)
          .set_dim({B, 1, 1, 1}).set_stride({1, 1, 1, 1}));
      bwd_opts.set_padding_mask(true).set_seq_len_q(sl_q).set_seq_len_kv(sl_kv);
    }
  }
  const auto [dq, dk, dv] = graph.sdpa_backward(q_t, k_t, v_t, o_t, do_t, stats_t, bwd_opts);
  dq->set_uid(kGradQuery).set_output(true).set_data_type(io_dt)
      .set_dim(query.sizes().vec()).set_stride(DescriptorStridesFrom(query.sizes(), dq_strides));
  dk->set_uid(kGradKey).set_output(true).set_data_type(io_dt)
      .set_dim(key.sizes().vec()).set_stride(DescriptorStridesFrom(key.sizes(), dk_strides));
  dv->set_uid(kGradValue).set_output(true).set_data_type(io_dt)
      .set_dim(value.sizes().vec()).set_stride(DescriptorStridesFrom(value.sizes(), dv_strides));

  auto st = graph.validate();
  if (!st.is_good()) {
    if (DebugAttn()) std::cerr << "[cudnn_sdpa] bwd validate failed: " << st.get_message() << "\n";
    return nullptr;
  }
  st = graph.build_operation_graph(handle);
  if (!st.is_good()) {
    if (DebugAttn()) std::cerr << "[cudnn_sdpa] bwd build_op_graph failed: " << st.get_message() << "\n";
    return nullptr;
  }
  for (auto mode : {fe::HeurMode_t::A, fe::HeurMode_t::FALLBACK}) {
    if (!graph.create_execution_plans({mode}).is_good()) continue;
    std::vector<fe::NumericalNote_t> notes = {fe::NumericalNote_t::DOWN_CONVERT_INPUTS};
    if (deterministic) notes.push_back(fe::NumericalNote_t::NONDETERMINISTIC);
    graph.deselect_numeric_notes(notes);
    if (graph.check_support(handle).is_good() &&
        graph.build_plans(handle, fe::BuildPlanPolicy_t::HEURISTICS_CHOICE).is_good() &&
        graph.get_workspace_size(plan->workspace_size).is_good()) {
      if (DebugAttn()) {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::cerr << "[cudnn_sdpa] BUILT BWD B=" << B << " H=" << H << "/" << key.size(1)
                  << " S=" << Sq << " D=" << query.size(3) << " bias=" << bias.defined()
                  << " pad=" << use_padding_mask << " in " << ms << "ms\n";
      }
      return plan;
    }
  }
  if (DebugAttn()) std::cerr << "[cudnn_sdpa] bwd no plan (dyn=" << use_dynamic_cache << ", pad=" << use_padding_mask << ", det=" << deterministic << ")\n";
  return nullptr;
}

std::unique_ptr<AttentionPlan> BuildBackwardPlan(
    cudnnHandle_t handle, const std::shared_ptr<fe::KernelCache>& kernel_cache,
    const at::Tensor& query, const at::Tensor& key,
    const at::Tensor& value, const std::vector<int64_t>& out_strides,
    const at::Tensor& bias, const std::vector<int64_t>& dq_strides,
    const std::vector<int64_t>& dk_strides, const std::vector<int64_t>& dv_strides,
    bool causal, bool use_padding_mask, float scale, bool deterministic) {
  if (false && kernel_cache) {
    if (auto p = BuildBackwardPlanImpl(handle, kernel_cache, true, query, key, value, out_strides,
                                       bias, dq_strides, dk_strides, dv_strides,
                                       causal, use_padding_mask, scale, deterministic)) {
      return p;
    }
  }
  return BuildBackwardPlanImpl(handle, nullptr, false, query, key, value, out_strides,
                               bias, dq_strides, dk_strides, dv_strides,
                               causal, use_padding_mask, scale, deterministic);
}

PlanKey MakeKeyFromDims(
    c10::IntArrayRef q_sizes, const std::vector<int64_t>& q_strides,
    c10::IntArrayRef k_sizes, const std::vector<int64_t>& k_strides,
    const at::Tensor& bias, at::ScalarType dtype,
    bool generate_stats, bool causal, bool use_padding_mask,
    float scale, bool deterministic) {
  PlanKey sig{};
  auto it = sig.begin();
  for (auto s : q_sizes) *it++ = s;
  for (auto st : q_strides) *it++ = st;
  for (auto s : k_sizes) *it++ = s;
  for (auto st : k_strides) *it++ = st;
  for (auto s : k_sizes) *it++ = s;
  for (auto st : k_strides) *it++ = st;
  for (auto s : q_sizes) *it++ = s;
  for (auto st : q_strides) *it++ = st;
  if (bias.defined()) {
    for (auto s : bias.sizes()) *it++ = s;
    for (auto st : bias.strides()) *it++ = st;
  } else {
    for (int i = 0; i < 8; ++i) *it++ = -1;
  }
  *it++ = static_cast<int64_t>(dtype);
  *it++ = generate_stats ? 1 : 0;
  *it++ = causal ? 1 : 0;
  *it++ = use_padding_mask ? 1 : 0;
  *it++ = deterministic ? 1 : 0;
  uint32_t scale_bits = 0;
  std::memcpy(&scale_bits, &scale, sizeof(scale_bits));
  *it = scale_bits;
  return sig;
}

PlanKey MakeKey(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::vector<int64_t>& out_strides, const at::Tensor& bias,
    bool generate_stats, bool causal, bool use_padding_mask,
    float scale, bool deterministic) {
  return MakeKeyFromDims(
      query.sizes(), out_strides, key.sizes(), ContiguousStrides(key.sizes()),
      bias, query.scalar_type(), generate_stats, causal, use_padding_mask,
      scale, deterministic);
}

bool ValidateInputs(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    bool enable_gqa) {
  const auto device = query.device();
  const auto dtype = query.scalar_type();
  if (dtype != at::kBFloat16 && dtype != at::kHalf) return false;
  if (!device.is_privateuseone() || !SupportsTensor(query, device, dtype) ||
      !SupportsTensor(key, device, dtype) || !SupportsTensor(value, device, dtype)) {
    return false;
  }
  if (!key.sizes().equals(value.sizes()) || key.size(0) != query.size(0) ||
      query.size(3) != key.size(3) || key.size(3) < 8 || key.size(3) > 256 ||
      (key.size(3) % 8) != 0 || (query.size(1) % key.size(1)) != 0 ||
      (!enable_gqa && query.size(1) != key.size(1))) {
    return false;
  }
  return true;
}

at::Tensor PrepareBias(const std::optional<at::Tensor>& attn_mask,
                       const at::Tensor& query, const at::Tensor& key,
                       int64_t sq_pad, int64_t sk_pad, cudaStream_t stream) {
  if (!attn_mask || !attn_mask->defined()) return {};
  at::Tensor m = *attn_mask;
  if (m.device() != query.device() || m.numel() == 0) return {};
  if (m.dim() == 2) {
    m = m.unsqueeze(0).unsqueeze(0);
  } else if (m.dim() == 3) {
    m = m.unsqueeze(1);
  }
  if (m.dim() != 4) return {};
  const int64_t Sq = query.size(2), Sk = key.size(2);
  if ((m.size(0) != 1 && m.size(0) != query.size(0)) ||
      (m.size(1) != 1 && m.size(1) != query.size(1)) ||
      (m.size(2) != 1 && m.size(2) != Sq) ||
      (m.size(3) != 1 && m.size(3) != Sk)) {
    return {};
  }
  // Fast single-kernel conversion + padding (replaces 6 kernels + 3 full allocations!)
  if (auto fast_bias = TryBuildPaddedBias(m, query.scalar_type(), Sq, Sk, sq_pad, sk_pad);
      fast_bias.defined()) {
    return fast_bias;
  }
  return {};
}

std::pair<at::Tensor, at::Tensor> ExecuteForwardWithStats(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const at::Tensor& bias, const at::Tensor& seq_len_q, const at::Tensor& seq_len_kv,
    bool causal, bool use_padding_mask, double scale) {
  const auto device = query.device();
  const c10::OptionalDeviceGuard guard(device);
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  auto* state = GetDevicePlans(device.index());
  TORCH_CHECK(state != nullptr, "cuDNN handle unavailable in SDPA forward");

  std::lock_guard<std::mutex> lock(state->mu);
  if (state->stream != stream) {
    TORCH_CHECK(cudnnSetStream(state->handle, stream) == CUDNN_STATUS_SUCCESS,
                "cudnnSetStream failed in SDPA forward");
    state->stream = stream;
  }

  const float factor = static_cast<float>(scale);
  const bool deterministic = at::globalContext().deterministicAlgorithms();
  const auto out_strides = ContiguousStrides(query.sizes());
  auto output = at::empty(query.sizes(), query.options());
  auto stats = at::empty({query.size(0), query.size(1), query.size(2), 1},
                         query.options().dtype(at::kFloat));

  const auto key_sig = MakeKey(
      query, key, value, out_strides, bias, true, causal, use_padding_mask, factor, deterministic);
  auto it = state->fwd_plans.find(key_sig);
  if (it == state->fwd_plans.end()) {
    if (state->fwd_plans.size() >= kPlanLimit) state->fwd_plans.clear();
    it = state->fwd_plans.emplace(
        key_sig,
        BuildForwardPlan(state->handle, state->kernel_cache, query, key, value, out_strides, bias, true,
                         causal, use_padding_mask, factor, deterministic)).first;
  }
  TORCH_CHECK(it->second != nullptr, "cuDNN SDPA forward plan missing");
  auto& compiled = *it->second;
  at::Tensor workspace;
  if (compiled.workspace_size > 0) {
    workspace = at::empty({compiled.workspace_size}, query.options().dtype(at::kByte));
  }
  std::unordered_map<int64_t, void*> pointers{
      {kQuery, const_cast<void*>(query.const_data_ptr())},
      {kKey, const_cast<void*>(key.const_data_ptr())},
      {kValue, const_cast<void*>(value.const_data_ptr())},
      {kOutput, output.mutable_data_ptr()},
      {kStats, stats.mutable_data_ptr()},
  };
  if (bias.defined()) pointers[kBias] = const_cast<void*>(bias.const_data_ptr());
  if (use_padding_mask) {
    pointers[kSeqLenQ] = const_cast<void*>(seq_len_q.const_data_ptr());
    pointers[kSeqLenKV] = const_cast<void*>(seq_len_kv.const_data_ptr());
  }

  auto status = compiled.graph.execute(
      state->handle, pointers, workspace.defined() ? workspace.mutable_data_ptr() : nullptr);
  TORCH_CHECK(status.is_good(), "cuDNN SDPA forward execute failed: ", status.get_message());
  return {output, stats};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> ExecuteBackward(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const at::Tensor& output, const at::Tensor& stats, const at::Tensor& bias,
    const at::Tensor& seq_len_q, const at::Tensor& seq_len_kv,
    const at::Tensor& grad_output_in, bool causal, bool use_padding_mask, double scale) {
  const auto device = query.device();
  const c10::OptionalDeviceGuard guard(device);
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  auto* state = GetDevicePlans(device.index());
  TORCH_CHECK(state != nullptr, "cuDNN handle unavailable in SDPA backward");

  at::Tensor grad_out = PadSeqDim(grad_output_in, query.size(2), stream);

  std::lock_guard<std::mutex> lock(state->mu);
  if (state->stream != stream) {
    TORCH_CHECK(cudnnSetStream(state->handle, stream) == CUDNN_STATUS_SUCCESS,
                "cudnnSetStream failed in SDPA backward");
    state->stream = stream;
  }

  const float factor = static_cast<float>(scale);
  const bool deterministic = at::globalContext().deterministicAlgorithms();
  const auto out_strides = output.strides().vec();
  const auto dq_strides = ContiguousStrides(query.sizes());
  const auto dk_strides = ContiguousStrides(key.sizes());
  const auto dv_strides = ContiguousStrides(value.sizes());
  auto dq = at::empty(query.sizes(), query.options());
  auto dk = at::empty(key.sizes(), key.options());
  auto dv = at::empty(value.sizes(), value.options());

  const auto key_sig = MakeKey(
      query, key, value, out_strides, bias, true, causal, use_padding_mask, factor, deterministic);
  auto it = state->bwd_plans.find(key_sig);
  if (it == state->bwd_plans.end()) {
    if (state->bwd_plans.size() >= kPlanLimit) state->bwd_plans.clear();
    it = state->bwd_plans.emplace(
        key_sig,
        BuildBackwardPlan(state->handle, state->kernel_cache, query, key, value, out_strides, bias,
                          dq_strides, dk_strides, dv_strides, causal, use_padding_mask,
                          factor, deterministic)).first;
  }
  TORCH_CHECK(it->second != nullptr, "cuDNN SDPA backward plan missing");
  auto& compiled = *it->second;
  at::Tensor workspace;
  if (compiled.workspace_size > 0) {
    workspace = at::empty({compiled.workspace_size}, query.options().dtype(at::kByte));
  }
  std::unordered_map<int64_t, void*> pointers{
      {kQuery, const_cast<void*>(query.const_data_ptr())},
      {kKey, const_cast<void*>(key.const_data_ptr())},
      {kValue, const_cast<void*>(value.const_data_ptr())},
      {kOutput, const_cast<void*>(output.const_data_ptr())},
      {kGradOutput, const_cast<void*>(grad_out.const_data_ptr())},
      {kStats, const_cast<void*>(stats.const_data_ptr())},
      {kGradQuery, dq.mutable_data_ptr()},
      {kGradKey, dk.mutable_data_ptr()},
      {kGradValue, dv.mutable_data_ptr()},
  };
  if (bias.defined()) pointers[kBias] = const_cast<void*>(bias.const_data_ptr());
  if (use_padding_mask) {
    pointers[kSeqLenQ] = const_cast<void*>(seq_len_q.const_data_ptr());
    pointers[kSeqLenKV] = const_cast<void*>(seq_len_kv.const_data_ptr());
  }

  auto status = compiled.graph.execute(
      state->handle, pointers, workspace.defined() ? workspace.mutable_data_ptr() : nullptr);
  TORCH_CHECK(status.is_good(), "cuDNN SDPA backward execute failed: ", status.get_message());
  return {dq, dk, dv};
}

class CuDnnSdpaNoBiasFn : public torch::autograd::Function<CuDnnSdpaNoBiasFn> {
 public:
  static at::Tensor forward(
      torch::autograd::AutogradContext* ctx,
      const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
      bool causal, bool use_padding_mask, int64_t sq_pad, int64_t sk_pad, double scale) {
    const auto device = query.device();
    const c10::OptionalDeviceGuard guard(device);
    const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
    const int64_t sq_orig = query.size(2);
    const int64_t sk_orig = key.size(2);
    auto q_p = PadSeqDim(query, sq_pad, stream);
    auto k_p = PadSeqDim(key, sk_pad, stream);
    auto v_p = PadSeqDim(value, sk_pad, stream);
    at::Tensor sl_q, sl_kv;
    if (use_padding_mask) {
      auto* state = GetDevicePlans(device.index());
      std::lock_guard<std::mutex> lock(state->mu);
      sl_q = GetSeqLenTensor(state, query.size(0), sq_orig, device);
      sl_kv = GetSeqLenTensor(state, query.size(0), sk_orig, device);
    }
    auto [out_p, stats] = ExecuteForwardWithStats(
        q_p, k_p, v_p, at::Tensor(), sl_q, sl_kv, causal, use_padding_mask, scale);
    if (use_padding_mask) {
      ctx->save_for_backward({q_p, k_p, v_p, out_p, stats, sl_q, sl_kv});
    } else {
      ctx->save_for_backward({q_p, k_p, v_p, out_p, stats});
    }
    ctx->saved_data["causal"] = causal;
    ctx->saved_data["use_padding_mask"] = use_padding_mask;
    ctx->saved_data["sq_orig"] = sq_orig;
    ctx->saved_data["sk_orig"] = sk_orig;
    ctx->saved_data["scale"] = scale;
    return sq_orig == sq_pad ? out_p : out_p.narrow(2, 0, sq_orig).contiguous();
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    const auto saved = ctx->get_saved_variables();
    const bool use_padding_mask = ctx->saved_data["use_padding_mask"].toBool();
    const int64_t sq_orig = ctx->saved_data["sq_orig"].toInt();
    const int64_t sk_orig = ctx->saved_data["sk_orig"].toInt();
    const at::Tensor sl_q = use_padding_mask ? saved[5] : at::Tensor();
    const at::Tensor sl_kv = use_padding_mask ? saved[6] : at::Tensor();
    auto [dq, dk, dv] = ExecuteBackward(
        saved[0], saved[1], saved[2], saved[3], saved[4], at::Tensor(),
        sl_q, sl_kv, grad_outputs[0], ctx->saved_data["causal"].toBool(),
        use_padding_mask, ctx->saved_data["scale"].toDouble());
    if (dq.size(2) != sq_orig) dq = dq.narrow(2, 0, sq_orig).contiguous();
    if (dk.size(2) != sk_orig) dk = dk.narrow(2, 0, sk_orig).contiguous();
    if (dv.size(2) != sk_orig) dv = dv.narrow(2, 0, sk_orig).contiguous();
    return {dq, dk, dv, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

class CuDnnSdpaBiasFn : public torch::autograd::Function<CuDnnSdpaBiasFn> {
 public:
  static at::Tensor forward(
      torch::autograd::AutogradContext* ctx,
      const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
      const at::Tensor& bias_pad, int64_t sq_pad, int64_t sk_pad, double scale) {
    const auto device = query.device();
    const c10::OptionalDeviceGuard guard(device);
    const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
    const int64_t sq_orig = query.size(2);
    const int64_t sk_orig = key.size(2);
    auto q_p = PadSeqDim(query, sq_pad, stream);
    auto k_p = PadSeqDim(key, sk_pad, stream);
    auto v_p = PadSeqDim(value, sk_pad, stream);
    auto [out_p, stats] = ExecuteForwardWithStats(
        q_p, k_p, v_p, bias_pad, at::Tensor(), at::Tensor(), false, false, scale);
    ctx->save_for_backward({q_p, k_p, v_p, out_p, stats, bias_pad});
    ctx->saved_data["sq_orig"] = sq_orig;
    ctx->saved_data["sk_orig"] = sk_orig;
    ctx->saved_data["scale"] = scale;
    return sq_orig == sq_pad ? out_p : out_p.narrow(2, 0, sq_orig).contiguous();
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    const auto saved = ctx->get_saved_variables();
    const int64_t sq_orig = ctx->saved_data["sq_orig"].toInt();
    const int64_t sk_orig = ctx->saved_data["sk_orig"].toInt();
    auto [dq, dk, dv] = ExecuteBackward(
        saved[0], saved[1], saved[2], saved[3], saved[4], saved[5],
        at::Tensor(), at::Tensor(), grad_outputs[0], false, false,
        ctx->saved_data["scale"].toDouble());
    if (dq.size(2) != sq_orig) dq = dq.narrow(2, 0, sq_orig).contiguous();
    if (dk.size(2) != sk_orig) dk = dk.narrow(2, 0, sk_orig).contiguous();
    if (dv.size(2) != sk_orig) dv = dv.narrow(2, 0, sk_orig).contiguous();
    return {dq, dk, dv, at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
  }
};

}  // namespace

at::Tensor TryCuDnnAttention(const at::Tensor& query, const at::Tensor& key,
                             const at::Tensor& value, bool causal,
                             std::optional<double> scale, bool enable_gqa) {
  if (!ValidateInputs(query, key, value, enable_gqa)) return {};
  const float factor = static_cast<float>(scale.value_or(1.0 / std::sqrt(static_cast<double>(query.size(3)))));
  if (!std::isfinite(factor)) return {};
  const auto device = query.device();
  const c10::OptionalDeviceGuard guard(device);
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));
  auto* state = GetDevicePlans(device.index());
  if (!state) return {};

  const bool deterministic = at::globalContext().deterministicAlgorithms();
  const int64_t sq_orig = query.size(2), sk_orig = key.size(2);
  const int64_t sq_pad = BucketSeqLen(sq_orig), sk_pad = BucketSeqLen(sk_orig);
  // Always use padding_mask=true so exact-bucket and sub-bucket lengths share ONE plan!
  constexpr bool use_pad = true;
  auto q_p = PadSeqDim(query, sq_pad, stream);
  auto k_p = PadSeqDim(key, sk_pad, stream);
  auto v_p = PadSeqDim(value, sk_pad, stream);
  const auto strides = ContiguousStrides(q_p.sizes());
  const at::Tensor no_bias;
  const auto sig = MakeKey(q_p, k_p, v_p, strides, no_bias, false, causal, use_pad, factor, deterministic);

  std::lock_guard<std::mutex> lock(state->mu);
  if (state->stream != stream) {
    if (cudnnSetStream(state->handle, stream) != CUDNN_STATUS_SUCCESS) return {};
    state->stream = stream;
  }
  auto it = state->fwd_plans.find(sig);
  if (it == state->fwd_plans.end()) {
    if (state->fwd_plans.size() >= kPlanLimit) state->fwd_plans.clear();
    it = state->fwd_plans.emplace(
        sig, BuildForwardPlan(state->handle, state->kernel_cache, q_p, k_p, v_p, strides, no_bias, false,
                              causal, use_pad, factor, deterministic)).first;
  }
  if (!it->second) return {};
  auto& compiled = *it->second;
  auto output = at::empty(q_p.sizes(), q_p.options());
  at::Tensor workspace;
  if (compiled.workspace_size > 0) {
    workspace = at::empty({compiled.workspace_size}, q_p.options().dtype(at::kByte));
  }
  auto sl_q = GetSeqLenTensor(state, q_p.size(0), sq_orig, device);
  auto sl_kv = GetSeqLenTensor(state, q_p.size(0), sk_orig, device);
  std::unordered_map<int64_t, void*> pointers{
      {kQuery, const_cast<void*>(q_p.const_data_ptr())},
      {kKey, const_cast<void*>(k_p.const_data_ptr())},
      {kValue, const_cast<void*>(v_p.const_data_ptr())},
      {kOutput, output.mutable_data_ptr()},
      {kSeqLenQ, const_cast<void*>(sl_q.const_data_ptr())},
      {kSeqLenKV, const_cast<void*>(sl_kv.const_data_ptr())},
  };
  auto status = compiled.graph.execute(
      state->handle, pointers, workspace.defined() ? workspace.mutable_data_ptr() : nullptr);
  TORCH_CHECK(status.is_good(), "cuDNN attention failed: ", status.get_message());
  return sq_orig == sq_pad ? output : output.narrow(2, 0, sq_orig).contiguous();
}

at::Tensor TryCuDnnAttentionWithMask(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& attn_mask, bool causal,
    std::optional<double> scale, bool enable_gqa) {
  if (!at::globalContext().userEnabledCuDNNSDP()) return {};
  if (!ValidateInputs(query, key, value, enable_gqa)) return {};
  if (attn_mask && attn_mask->defined() && causal) return {};
  const double resolved_scale = scale.value_or(1.0 / std::sqrt(static_cast<double>(query.size(3))));
  const float factor = static_cast<float>(resolved_scale);
  if (!std::isfinite(factor)) return {};

  const auto device = query.device();
  const c10::OptionalDeviceGuard guard(device);
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));

  const int64_t sq_orig = query.size(2), sk_orig = key.size(2);
  const int64_t sq_pad = BucketSeqLen(sq_orig), sk_pad = BucketSeqLen(sk_orig);
  const bool has_mask = (attn_mask && attn_mask->defined());
  const bool use_pad_mask = !has_mask;

  at::Tensor bias_pad;
  if (has_mask) {
    bias_pad = PrepareBias(attn_mask, query, key, sq_pad, sk_pad, stream);
    if (!bias_pad.defined()) return {};
  }

  auto* state = GetDevicePlans(device.index());
  if (!state) return {};

  // Reuse generate_stats=true fwd_plans shared with TryCuDnnAttentionAutograd so
  // gradient checkpointing 1st forward (no_grad) and recompute share ONE plan!
  auto q_p = PadSeqDim(query, sq_pad, stream);
  auto k_p = PadSeqDim(key, sk_pad, stream);
  auto v_p = PadSeqDim(value, sk_pad, stream);
  at::Tensor sl_q, sl_kv;
  if (use_pad_mask) {
    std::lock_guard<std::mutex> lock(state->mu);
    sl_q = GetSeqLenTensor(state, query.size(0), sq_orig, device);
    sl_kv = GetSeqLenTensor(state, query.size(0), sk_orig, device);
  }
  const bool deterministic = at::globalContext().deterministicAlgorithms();
  const auto out_strides = ContiguousStrides(q_p.sizes());
  const auto sig = MakeKey(
      q_p, k_p, v_p, out_strides, bias_pad, true, causal, use_pad_mask, factor, deterministic);

  {
    std::lock_guard<std::mutex> lock(state->mu);
    if (state->stream != stream) {
      if (cudnnSetStream(state->handle, stream) != CUDNN_STATUS_SUCCESS) return {};
      state->stream = stream;
    }
    auto fit = state->fwd_plans.find(sig);
    if (fit == state->fwd_plans.end()) {
      if (state->fwd_plans.size() >= kPlanLimit) state->fwd_plans.clear();
      fit = state->fwd_plans.emplace(
          sig, BuildForwardPlan(state->handle, state->kernel_cache, q_p, k_p, v_p, out_strides, bias_pad, true,
                                causal, use_pad_mask, factor, deterministic)).first;
    }
    if (!fit->second) return {};
    auto& compiled = *fit->second;
    auto out_p = at::empty(q_p.sizes(), q_p.options());
    auto stats = at::empty({q_p.size(0), q_p.size(1), q_p.size(2), 1}, q_p.options().dtype(at::kFloat));
    at::Tensor workspace;
    if (compiled.workspace_size > 0) {
      workspace = at::empty({compiled.workspace_size}, q_p.options().dtype(at::kByte));
    }
    std::unordered_map<int64_t, void*> pointers{
        {kQuery, const_cast<void*>(q_p.const_data_ptr())},
        {kKey, const_cast<void*>(k_p.const_data_ptr())},
        {kValue, const_cast<void*>(v_p.const_data_ptr())},
        {kOutput, out_p.mutable_data_ptr()},
        {kStats, stats.mutable_data_ptr()},
    };
    if (bias_pad.defined()) pointers[kBias] = const_cast<void*>(bias_pad.const_data_ptr());
    if (use_pad_mask) {
      pointers[kSeqLenQ] = const_cast<void*>(sl_q.const_data_ptr());
      pointers[kSeqLenKV] = const_cast<void*>(sl_kv.const_data_ptr());
    }
    auto status = compiled.graph.execute(
        state->handle, pointers, workspace.defined() ? workspace.mutable_data_ptr() : nullptr);
    TORCH_CHECK(status.is_good(), "cuDNN SDPA no_grad execute failed: ", status.get_message());
    return sq_orig == sq_pad ? out_p : out_p.narrow(2, 0, sq_orig).contiguous();
  }
}

at::Tensor TryCuDnnAttentionAutograd(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& attn_mask, bool causal,
    std::optional<double> scale, bool enable_gqa) {
  if (!at::globalContext().userEnabledCuDNNSDP()) return {};
  if (!ValidateInputs(query, key, value, enable_gqa)) return {};
  if (attn_mask && attn_mask->defined() && causal) return {};
  const double resolved_scale = scale.value_or(1.0 / std::sqrt(static_cast<double>(query.size(3))));
  const float factor = static_cast<float>(resolved_scale);
  if (!std::isfinite(factor)) return {};

  const auto device = query.device();
  const c10::OptionalDeviceGuard guard(device);
  const auto stream = reinterpret_cast<cudaStream_t>(GetCurrentStreamForDevice(device.index()));

  const int64_t sq_orig = query.size(2), sk_orig = key.size(2);
  const int64_t sq_pad = BucketSeqLen(sq_orig), sk_pad = BucketSeqLen(sk_orig);
  const bool has_mask = (attn_mask && attn_mask->defined());
  // Always use padding_mask=true for non-bias SDPA so S==S_pad and S<S_pad share ONE plan!
  const bool use_pad_mask = !has_mask;

  at::Tensor bias_pad;
  if (has_mask) {
    bias_pad = PrepareBias(attn_mask, query, key, sq_pad, sk_pad, stream);
    if (!bias_pad.defined()) return {};
  }

  auto* state = GetDevicePlans(device.index());
  if (!state) return {};

  const bool deterministic = at::globalContext().deterministicAlgorithms();
  auto q_meta_sizes = std::vector<int64_t>{query.size(0), query.size(1), sq_pad, query.size(3)};
  auto k_meta_sizes = std::vector<int64_t>{key.size(0), key.size(1), sk_pad, key.size(3)};
  auto q_strides = ContiguousStrides(q_meta_sizes);
  auto k_strides = ContiguousStrides(k_meta_sizes);
  const auto sig = MakeKeyFromDims(
      q_meta_sizes, q_strides, k_meta_sizes, k_strides, bias_pad, query.scalar_type(),
      true, causal, use_pad_mask, factor, deterministic);

  {
    std::lock_guard<std::mutex> lock(state->mu);
    if (state->stream != stream) {
      if (cudnnSetStream(state->handle, stream) != CUDNN_STATUS_SUCCESS) return {};
      state->stream = stream;
    }
    auto fit = state->fwd_plans.find(sig);
    auto bit = state->bwd_plans.find(sig);
    if (fit == state->fwd_plans.end() || bit == state->bwd_plans.end()) {
      auto q_d = at::empty(q_meta_sizes, query.options());
      auto k_d = at::empty(k_meta_sizes, key.options());
      auto v_d = at::empty(k_meta_sizes, value.options());
      if (fit == state->fwd_plans.end()) {
        if (state->fwd_plans.size() >= kPlanLimit) state->fwd_plans.clear();
        fit = state->fwd_plans.emplace(
            sig, BuildForwardPlan(state->handle, state->kernel_cache, q_d, k_d, v_d, q_strides, bias_pad, true,
                                  causal, use_pad_mask, factor, deterministic)).first;
      }
      if (!fit->second) return {};
      if (bit == state->bwd_plans.end()) {
        if (state->bwd_plans.size() >= kPlanLimit) state->bwd_plans.clear();
        bit = state->bwd_plans.emplace(
            sig, BuildBackwardPlan(state->handle, state->kernel_cache, q_d, k_d, v_d, q_strides, bias_pad,
                                   q_strides, k_strides, k_strides, causal, use_pad_mask,
                                   factor, deterministic)).first;
      }
    }
    if (!fit->second || !bit->second) return {};
  }

  if (bias_pad.defined()) {
    return CuDnnSdpaBiasFn::apply(query, key, value, bias_pad, sq_pad, sk_pad, resolved_scale);
  }
  return CuDnnSdpaNoBiasFn::apply(query, key, value, causal, use_pad_mask, sq_pad, sk_pad, resolved_scale);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
CuDnnFlashAttnPaddedFwd(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const std::optional<at::Tensor>& seq_len, const std::optional<at::Tensor>& left_pad,
    bool causal, double scale) {
  TORCH_CHECK(ValidateInputs(query, key, value, /*enable_gqa=*/true),
              "CuDnnFlashAttnPaddedFwd: invalid inputs");
  const auto device = query.device();
  const c10::OptionalDeviceGuard guard(device);
  const int64_t B = query.size(0);
  const int64_t sq_orig = query.size(2);
  const int64_t sk_orig = key.size(2);
  const int64_t sq_pad = BucketSeqLen(sq_orig);
  const int64_t sk_pad = BucketSeqLen(sk_orig);

  at::Tensor sl_1d, sl_4d;
  if (seq_len && seq_len->defined()) {
    sl_1d = seq_len->to(device, at::kInt).contiguous().view({B});
    sl_4d = sl_1d.view({B, 1, 1, 1});
  } else {
    auto* state = GetDevicePlans(device.index());
    TORCH_CHECK(state != nullptr, "cuDNN handle unavailable in CuDnnFlashAttnPaddedFwd");
    std::lock_guard<std::mutex> lock(state->mu);
    sl_4d = GetSeqLenTensor(state, B, sq_orig, device);
  }
  at::Tensor lp_1d;
  if (left_pad && left_pad->defined()) {
    lp_1d = left_pad->to(device, at::kInt).contiguous().view({B});
  }

  at::Tensor q_p, k_p, v_p;
  if (!lp_1d.defined() && !sl_1d.defined() && sq_orig == sq_pad && sk_orig == sk_pad) {
    q_p = query.is_contiguous() ? query : query.contiguous();
    k_p = key.is_contiguous() ? key : key.contiguous();
    v_p = value.is_contiguous() ? value : value.contiguous();
  } else {
    q_p = TryShiftPadSeqDim(query, lp_1d, sl_1d, sq_pad);
    k_p = TryShiftPadSeqDim(key, lp_1d, sl_1d, sk_pad);
    v_p = TryShiftPadSeqDim(value, lp_1d, sl_1d, sk_pad);
  }

  auto [out_p, stats] = ExecuteForwardWithStats(
      q_p, k_p, v_p, at::Tensor(), sl_4d, sl_4d, causal, /*use_padding_mask=*/true, scale);
  auto out_bshd = TryUnshiftSeqDim(out_p, lp_1d, sl_1d, sq_orig, /*transpose_bshd=*/true);
  return {out_bshd, q_p, k_p, v_p, out_p, stats, sl_4d};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
CuDnnFlashAttnPaddedBwd(
    const at::Tensor& grad_out_bshd,
    const at::Tensor& q_p, const at::Tensor& k_p, const at::Tensor& v_p,
    const at::Tensor& out_p, const at::Tensor& stats, const at::Tensor& sl_q,
    const std::optional<at::Tensor>& left_pad,
    int64_t sq_orig, int64_t sk_orig, bool causal, double scale) {
  const auto device = q_p.device();
  const c10::OptionalDeviceGuard guard(device);
  const int64_t B = q_p.size(0);
  at::Tensor lp_1d;
  if (left_pad && left_pad->defined()) {
    lp_1d = left_pad->to(device, at::kInt).contiguous().view({B});
  }
  auto sl_1d = sl_q.view({B});
  auto go_bhsd = grad_out_bshd.transpose(1, 2);
  auto go_p = TryShiftPadSeqDim(go_bhsd, lp_1d, sl_1d, q_p.size(2));
  auto [dq_p, dk_p, dv_p] = ExecuteBackward(
      q_p, k_p, v_p, out_p, stats, at::Tensor(), sl_q, sl_q, go_p, causal,
      /*use_padding_mask=*/true, scale);
  auto dq = TryUnshiftSeqDim(dq_p, lp_1d, sl_1d, sq_orig, /*transpose_bshd=*/false);
  auto dk = TryUnshiftSeqDim(dk_p, lp_1d, sl_1d, sk_orig, /*transpose_bshd=*/false);
  auto dv = TryUnshiftSeqDim(dv_p, lp_1d, sl_1d, sk_orig, /*transpose_bshd=*/false);
  return {dq, dk, dv};
}

namespace {
int64_t BucketVarlenBatch(int64_t b) {
  if (b <= 1) return 1;
  if (b <= 4) return 4;
  if (b <= 8) return 8;
  if (b <= 14) return 14;
  if (b <= 24) return 24;
  return ((b + 15) / 16) * 16;
}
}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
CuDnnFlashAttnVarlenFwd(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& value,
    const at::Tensor& cu_seqlens, int64_t max_seqlen, bool causal, double scale) {
  TORCH_CHECK(query.dim() == 4 && query.size(0) == 1 &&
              ValidateInputs(query, key, value, /*enable_gqa=*/true),
              "CuDnnFlashAttnVarlenFwd: invalid inputs");
  const auto device = query.device();
  const c10::OptionalDeviceGuard guard(device);
  auto cu = cu_seqlens.to(device, at::kInt).contiguous().view({-1});
  const int64_t B = cu.numel() - 1;
  TORCH_CHECK(B > 0, "CuDnnFlashAttnVarlenFwd: empty cu_seqlens");
  const int64_t b_pad = BucketVarlenBatch(B);
  const int64_t total_s = query.size(2);
  const int64_t s_pad = BucketSeqLen(max_seqlen);

  auto sl_4d = at::full({b_pad, 1, 1, 1}, 1, cu.options());
  sl_4d.narrow(0, 0, B).copy_((cu.narrow(0, 1, B) - cu.narrow(0, 0, B)).view({B, 1, 1, 1}));
  auto q_p = TryPackVarlenSeq(query, cu, b_pad, s_pad);
  auto k_p = TryPackVarlenSeq(key, cu, b_pad, s_pad);
  auto v_p = TryPackVarlenSeq(value, cu, b_pad, s_pad);
  auto [out_p, stats] = ExecuteForwardWithStats(
      q_p, k_p, v_p, at::Tensor(), sl_4d, sl_4d, causal, /*use_padding_mask=*/true, scale);
  auto out_bshd = TryUnpackVarlenSeq(out_p, cu, total_s, /*transpose_bshd=*/true);
  return {out_bshd, q_p, k_p, v_p, out_p, stats, sl_4d};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
CuDnnFlashAttnVarlenBwd(
    const at::Tensor& grad_out_bshd,
    const at::Tensor& q_p, const at::Tensor& k_p, const at::Tensor& v_p,
    const at::Tensor& out_p, const at::Tensor& stats, const at::Tensor& sl_q,
    const at::Tensor& cu_seqlens, int64_t total_s, bool causal, double scale) {
  const auto device = q_p.device();
  const c10::OptionalDeviceGuard guard(device);
  auto cu = cu_seqlens.to(device, at::kInt).contiguous().view({-1});
  auto go_bhsd = grad_out_bshd.transpose(1, 2);
  auto go_p = TryPackVarlenSeq(go_bhsd, cu, q_p.size(0), q_p.size(2));
  auto [dq_p, dk_p, dv_p] = ExecuteBackward(
      q_p, k_p, v_p, out_p, stats, at::Tensor(), sl_q, sl_q, go_p, causal,
      /*use_padding_mask=*/true, scale);
  auto dq = TryUnpackVarlenSeq(dq_p, cu, total_s, /*transpose_bshd=*/false);
  auto dk = TryUnpackVarlenSeq(dk_p, cu, total_s, /*transpose_bshd=*/false);
  auto dv = TryUnpackVarlenSeq(dv_p, cu, total_s, /*transpose_bshd=*/false);
  return {dq, dk, dv};
}

}  // namespace flagos::nvidia
