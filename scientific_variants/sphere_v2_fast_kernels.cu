// Float32 CUDA kernels for fixed V2 transpose reductions and Hermite contraction.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {
constexpr int threads = 128;

__global__ void transpose_select(
    const float* grad, const int64_t* inverse, float* out,
    int source, int selected, int width, int size) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size) return;
  int col = i % source;
  const float* row = grad + (i / source) * selected;
  float value = 0.f;
  for (int k = 0; k < width; ++k) {
    int64_t j = inverse[col * width + k];
    if (j >= 0) value += row[j];
  }
  out[i] = value;
}

__global__ void residual_forward(
    const float* real, const float* imag, const float* scale,
    const int64_t* indices, float* output, int terms, int width, int size) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= size) return;
  int row = k / 72, channel = (k / 36) % 2, slot = k % 36;
  float r = 0.f, i = 0.f;
  for (int j = 0; j < width; ++j) {
    int64_t term = indices[slot * width + j];
    if (term < terms) {
      float weight = scale[(row * 2 + channel) * terms + term];
      r += real[row * terms + term] * weight;
      i += imag[row * terms + term] * weight;
    }
  }
  output[(row * 2 + channel) * 72 + slot] = r;
  output[(row * 2 + channel) * 72 + slot + 36] = i;
}

__global__ void residual_backward(
    const float* grad, const float* real, const float* imag, const float* scale,
    const int64_t* slots, float* grad_real, float* grad_imag, float* grad_scale,
    int terms, int size) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= size) return;
  int row = k / terms, term = k % terms;
  int64_t slot = slots[term];
  float r = 0.f, i = 0.f;
  for (int channel = 0; channel < 2; ++channel) {
    const float* g = grad + (row * 2 + channel) * 72 + slot;
    int offset = (row * 2 + channel) * terms + term;
    r += g[0] * scale[offset];
    i += g[36] * scale[offset];
    grad_scale[offset] = g[0] * real[k] + g[36] * imag[k];
  }
  grad_real[k] = r;
  grad_imag[k] = i;
}

__global__ void anchor_forward(
    const float* table, const int64_t* ix, const float* wx, const int64_t* iy,
    const float* wy, float* output, int columns, int n_y, int size) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= size) return;
  int row = k / columns, channel = k % columns;
  float value = 0.f;
  for (int a = 0; a < 4; ++a) {
    float inner = 0.f;
    for (int b = 0; b < 4; ++b) {
      int64_t index = (ix[row * 4 + a] * n_y + iy[row * 4 + b]) * columns + channel;
      inner += table[index] * wy[row * 4 + b];
    }
    value += inner * wx[row * 4 + a];
  }
  output[k] = value;
}

__global__ void anchor_backward(
    const float* grad, const float* table, const int64_t* ix, const float* wx,
    const int64_t* iy, const float* wy, float* gx, float* gy, int columns, int n_y) {
  int row = blockIdx.x, channel = threadIdx.x;
  __shared__ float sums[8][threads];
  float x[4] = {}, y[4] = {};
  if (channel < columns) {
    float upstream = grad[row * columns + channel];
    for (int a = 0; a < 4; ++a) {
      for (int b = 0; b < 4; ++b) {
        int64_t index = (ix[row * 4 + a] * n_y + iy[row * 4 + b]) * columns + channel;
        x[a] += table[index] * wy[row * 4 + b];
        y[b] += table[index] * wx[row * 4 + a];
      }
    }
    for (int a = 0; a < 4; ++a) {
      x[a] *= upstream;
      y[a] *= upstream;
    }
  }
  for (int a = 0; a < 4; ++a) {
    sums[a][channel] = x[a];
    sums[a + 4][channel] = y[a];
  }
  for (int n = threads / 2; n > 0; n /= 2) {
    __syncthreads();
    if (channel < n)
      for (int a = 0; a < 8; ++a) sums[a][channel] += sums[a][channel + n];
  }
  if (channel == 0)
    for (int a = 0; a < 4; ++a) {
      gx[row * 4 + a] = sums[a][0];
      gy[row * 4 + a] = sums[a + 4][0];
    }
}

void launched() {
  auto error = cudaGetLastError();
  TORCH_CHECK(error == cudaSuccess, "V2 CUDA kernel launch: ", cudaGetErrorString(error));
}
}  // namespace

torch::Tensor select_backward(torch::Tensor grad, torch::Tensor inverse) {
  const c10::cuda::CUDAGuard guard(grad.device());
  auto dims = grad.sizes().vec();
  int selected = dims.back(), source = inverse.size(0);
  dims.back() = source;
  auto out = torch::empty(dims, grad.options());
  int size = out.numel();
  if (size) {
    transpose_select<<<(size+threads-1)/threads,threads,0,at::cuda::getCurrentCUDAStream()>>>(
        grad.data_ptr<float>(), inverse.data_ptr<int64_t>(), out.data_ptr<float>(),
        source, selected, inverse.size(1), size);
    launched();
  }
  return out;
}

torch::Tensor reduce_forward(torch::Tensor r, torch::Tensor i, torch::Tensor scale,
                             torch::Tensor indices) {
  const c10::cuda::CUDAGuard guard(r.device());
  auto output = torch::empty({r.size(0), 2, 72}, r.options());
  int size = r.size(0) * 72;
  if (size) {
    residual_forward<<<(size+threads-1)/threads,threads,0,at::cuda::getCurrentCUDAStream()>>>(
        r.data_ptr<float>(),i.data_ptr<float>(),scale.data_ptr<float>(),
        indices.data_ptr<int64_t>(),output.data_ptr<float>(),r.size(1),indices.size(1),size);
    launched();
  }
  return output;
}

std::vector<torch::Tensor> reduce_backward(torch::Tensor grad, torch::Tensor r, torch::Tensor i,
                                          torch::Tensor scale, torch::Tensor slots) {
  const c10::cuda::CUDAGuard guard(r.device());
  auto gr = torch::empty_like(r), gi = torch::empty_like(i), gs = torch::empty_like(scale);
  int size = r.numel();
  if (size) {
    residual_backward<<<(size+threads-1)/threads,threads,0,at::cuda::getCurrentCUDAStream()>>>(
        grad.data_ptr<float>(),r.data_ptr<float>(),i.data_ptr<float>(),scale.data_ptr<float>(),
        slots.data_ptr<int64_t>(),gr.data_ptr<float>(),gi.data_ptr<float>(),gs.data_ptr<float>(),
        r.size(1),size);
    launched();
  }
  return {gr,gi,gs};
}

torch::Tensor spline_forward(torch::Tensor table, torch::Tensor ix, torch::Tensor wx,
                             torch::Tensor iy, torch::Tensor wy) {
  const c10::cuda::CUDAGuard guard(table.device());
  auto output = torch::empty({ix.size(0),table.size(2)},table.options());
  int size = output.numel();
  if (size) {
    anchor_forward<<<(size+threads-1)/threads,threads,0,at::cuda::getCurrentCUDAStream()>>>(
        table.data_ptr<float>(),ix.data_ptr<int64_t>(),wx.data_ptr<float>(),
        iy.data_ptr<int64_t>(),wy.data_ptr<float>(),output.data_ptr<float>(),
        table.size(2),table.size(1),size);
    launched();
  }
  return output;
}

std::vector<torch::Tensor> spline_backward(
    torch::Tensor grad, torch::Tensor table, torch::Tensor ix, torch::Tensor wx,
    torch::Tensor iy, torch::Tensor wy) {
  const c10::cuda::CUDAGuard guard(table.device());
  auto gx = torch::empty_like(wx), gy = torch::empty_like(wy);
  if (ix.size(0)) {
    TORCH_CHECK(table.size(2)<=threads,"Unexpected V2 spline column count");
    anchor_backward<<<ix.size(0),threads,0,at::cuda::getCurrentCUDAStream()>>>(
        grad.data_ptr<float>(),table.data_ptr<float>(),ix.data_ptr<int64_t>(),wx.data_ptr<float>(),
        iy.data_ptr<int64_t>(),wy.data_ptr<float>(),gx.data_ptr<float>(),gy.data_ptr<float>(),
        table.size(2),table.size(1));
    launched();
  }
  return {gx,gy};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("select_backward", &select_backward);
  m.def("reduce_forward", &reduce_forward);
  m.def("reduce_backward", &reduce_backward);
  m.def("spline_forward", &spline_forward);
  m.def("spline_backward", &spline_backward);
}
