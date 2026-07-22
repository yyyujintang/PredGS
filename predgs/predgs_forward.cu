#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

#define THREADS_PER_BLOCK 256
#define PI 3.14159265358979323846f

// Atomic max for floats
__device__ float atomicMaxFloat(float* address, float val) {
    int* address_as_int = (int*)address;
    int old = *address_as_int, assumed;
    do {
        assumed = old;
        old = atomicCAS(
            address_as_int,
            assumed,
            __float_as_int(fmaxf(val, __int_as_float(assumed)))
        );
    } while (assumed != old);
    return __int_as_float(old);
}

// Forward kernel: generate normalized colored Gaussian patch (centered at origin)
__global__ void predgs_forward_kernel(
    const float* __restrict__ coords,       // (BT, N, 2) unused in this kernel
    const float* __restrict__ scale,        // (BT, N, 2)
    const float* __restrict__ rotation,     // (BT, N)
    const float* __restrict__ grid,         // (K, K, 2)
    const float* __restrict__ colors,       // (BT, N, C)
    float* __restrict__ output,             // (BT*N*C*K*K)
    float* __restrict__ max_vals,           // (BT*N*C)
    int BT, int N, int C, int K
) {
    int bt = blockIdx.x;
    int n  = blockIdx.y;
    int tid = threadIdx.x;
    if (bt >= BT || n >= N) return;

    const int K2 = K * K;
    int idx = bt * N + n;

    // Load parameters
    float sx = scale[idx * 2 + 0];
    float sy = scale[idx * 2 + 1];
    float theta = rotation[idx];
    float c = cosf(theta), s = sinf(theta);
    float sx2 = sx * sx, sy2 = sy * sy;

    // Covariance and its inverse
    float cov00 = c*c*sx2 + s*s*sy2;
    float cov01 = c*s*(sx2 - sy2);
    float cov10 = cov01;
    float cov11 = s*s*sx2 + c*c*sy2;
    float det = cov00*cov11 - cov01*cov10;
    float inv_det = 1.0f / (det + 1e-6f);
    float inv00 =  cov11 * inv_det;
    float inv01 = -cov01 * inv_det;
    float inv10 = -cov10 * inv_det;
    float inv11 =  cov00 * inv_det;

    // Shared memory for per-channel max and gaussian values
    extern __shared__ float shared[];
    float* gvals = shared;       // [K*K]
    float* max_g = &shared[K2];  // single float

    // Loop over channels
    for (int c_idx = 0; c_idx < C; ++c_idx) {
        if (tid == 0) max_g[0] = 0.0f;
        __syncthreads();

        // Compute Gaussian values at each grid point
        for (int i = tid; i < K2; i += blockDim.x) {
            int y = i / K;
            int x = i % K;
            float gx = grid[(y*K + x)*2 + 0];
            float gy = grid[(y*K + x)*2 + 1];

            // Gaussian centered at origin
            float zx = inv00 * gx + inv01 * gy;
            float zy = inv10 * gx + inv11 * gy;
            float z = zx * gx + zy * gy;

            float norm = 1.0f / (2.0f * PI * sqrtf(det + 1e-6f));
            float g = norm * expf(-0.5f * z);
            gvals[i] = g;
            atomicMaxFloat(&max_g[0], g);
        }
        __syncthreads();

        // Normalize by max and apply color
        float inv_max = 1.0f / (max_g[0] + 1e-6f);
        if (tid == 0) {
            max_vals[idx * C + c_idx] = max_g[0];
        }

        for (int i = tid; i < K2; i += blockDim.x) {
            int y = i / K;
            int x = i % K;
            float g_norm = gvals[i] * inv_max;
            float color = colors[idx * C + c_idx];
            float val = g_norm * color;
            int out_idx = (((idx * C + c_idx) * K + y) * K + x);
            output[out_idx] = val;
        }
        __syncthreads();
    }
}

// Launcher
extern "C" void predgs_forward_launcher(
    torch::Tensor coords,
    torch::Tensor scale,
    torch::Tensor rotation,
    torch::Tensor grid,
    torch::Tensor colors,
    torch::Tensor output,
    torch::Tensor max_vals
) {
    const int BT = coords.size(0);
    const int N  = coords.size(1);
    const int C  = colors.size(2);
    const int K  = grid.size(0);
    

    // Zero out output buffers
    output.zero_();
    max_vals.zero_();

    dim3 blocks(BT, N);
    size_t shared_mem = (K * K + 1) * sizeof(float);

    predgs_forward_kernel<<<blocks, THREADS_PER_BLOCK, shared_mem>>>(
        coords.data_ptr<float>(),
        scale.data_ptr<float>(),
        rotation.data_ptr<float>(),
        grid.data_ptr<float>(),
        colors.data_ptr<float>(),
        output.data_ptr<float>(),
        max_vals.data_ptr<float>(),
        BT, N, C, K
    );
}

// #include <torch/extension.h>
// #include <cuda.h>
// #include <cuda_runtime.h>
// #include <math.h>

// #define THREADS_PER_BLOCK 256
// #define PI 3.14159265358979323846f

// __device__ float atomicMaxFloat(float* address, float val) {
//     int* address_as_int = (int*)address;
//     int old = *address_as_int, assumed;

//     do {
//         assumed = old;
//         old = atomicCAS(
//             address_as_int,
//             assumed,
//             __float_as_int(fmaxf(val, __int_as_float(assumed)))
//         );
//     } while (assumed != old);
//     return __int_as_float(old);
// }

// __global__ void predgs_forward_kernel(
//     const float* __restrict__ coords,
//     const float* __restrict__ scale,
//     const float* __restrict__ rotation,
//     const float* __restrict__ grid,
//     const float* __restrict__ colors,
//     float* __restrict__ output,
//     float* __restrict__ max_vals,
//     int BT, int N, int C, int K
// ) {
//     int bt = blockIdx.x;
//     int n = blockIdx.y;
//     int tid = threadIdx.x;

//     if (bt >= BT || n >= N) return;
//     const int K2 = K * K;
//     const int idx = bt * N + n;

//     float cx = coords[idx * 2 + 0];
//     float cy = coords[idx * 2 + 1];
//     float sx = scale[idx * 2 + 0];
//     float sy = scale[idx * 2 + 1];
//     float theta = rotation[idx];

//     float c = cosf(theta);
//     float s = sinf(theta);

//     float sx2 = sx * sx;
//     float sy2 = sy * sy;

//     float cov00 = c * c * sx2 + s * s * sy2;
//     float cov01 = c * s * (sx2 - sy2);
//     float cov10 = cov01;
//     float cov11 = s * s * sx2 + c * c * sy2;

//     float det = cov00 * cov11 - cov01 * cov10;
//     float inv_det = 1.0f / (det + 1e-6f);

//     float inv00 =  cov11 * inv_det;
//     float inv01 = -cov01 * inv_det;
//     float inv10 = -cov10 * inv_det;
//     float inv11 =  cov00 * inv_det;

//     extern __shared__ float shared[];
//     float* gvals = shared;
//     float* max_g = &shared[K2];

//     for (int c_idx = 0; c_idx < C; ++c_idx) {
//         if (tid == 0) max_g[0] = 1e-6f;
//         __syncthreads();

//         for (int i = tid; i < K2; i += blockDim.x) {
//             int y = i / K;
//             int x = i % K;
//             float dx = grid[(y * K + x) * 2 + 0] - cx;
//             float dy = grid[(y * K + x) * 2 + 1] - cy;

//             float zx = inv00 * dx + inv01 * dy;
//             float zy = inv10 * dx + inv11 * dy;
//             float z = zx * dx + zy * dy;

//             float norm = 1.0f / (2.0f * PI * sqrtf(det + 1e-6f));
//             float g = norm * expf(-0.5f * z);
//             gvals[i] = g;

//             atomicMaxFloat(&max_g[0], g);
//         }
//         __syncthreads();

//         float max_val = max_g[0] + 1e-6f;
//         if (tid == 0) {
//             max_vals[(idx * C) + c_idx] = max_val;
//         }

//         for (int i = tid; i < K2; i += blockDim.x) {
//             int y = i / K;
//             int x = i % K;
//             float g = gvals[i] / max_val;
//             float val = g * colors[(idx * C) + c_idx];
//             int out_idx = ((((idx * C) + c_idx) * K + y) * K + x);
//             output[out_idx] = val;
//         }
//         __syncthreads();
//     }
// }

// extern "C" void predgs_forward_launcher(
//     torch::Tensor coords,
//     torch::Tensor scale,
//     torch::Tensor rotation,
//     torch::Tensor grid,
//     torch::Tensor colors,
//     torch::Tensor output,
//     torch::Tensor max_vals
// ) {
//     const int BT = coords.size(0);
//     const int N = coords.size(1);
//     const int C = colors.size(2);
//     const int K = grid.size(0);

//     dim3 blocks(BT, N);
//     size_t shared_mem = K * K * sizeof(float) + sizeof(float);
//     predgs_forward_kernel<<<blocks, THREADS_PER_BLOCK, shared_mem>>>(
//         coords.data_ptr<float>(),
//         scale.data_ptr<float>(),
//         rotation.data_ptr<float>(),
//         grid.data_ptr<float>(),
//         colors.data_ptr<float>(),
//         output.data_ptr<float>(),
//         max_vals.data_ptr<float>(),
//         BT, N, C, K
//     );
// }
