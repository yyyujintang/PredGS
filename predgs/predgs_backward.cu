#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

#define THREADS_PER_BLOCK 256
#define PI 3.14159265358979323846f

// Backward kernel: compute gradients of scale, rotation, colors
__global__ void predgs_backward_kernel(
    const float* __restrict__ coords,       // (BT, N, 2) unused
    const float* __restrict__ scale,        // (BT, N, 2)
    const float* __restrict__ rotation,     // (BT, N)
    const float* __restrict__ grid,         // (K, K, 2)
    const float* __restrict__ colors,       // (BT, N, C)
    const float* __restrict__ grad_output,  // (BT*N*C*K*K)
    const float* __restrict__ max_vals,     // (BT*N*C)
    float* __restrict__ grad_coords,        // (BT, N, 2) unused
    float* __restrict__ grad_scale,         // (BT, N, 2)
    float* __restrict__ grad_rotation,      // (BT, N)
    float* __restrict__ grad_colors,        // (BT, N, C)
    int BT, int N, int C, int K
) {
    int b = blockIdx.x;
    int n = blockIdx.y;
    int idx = b * N + n;

    // Load forward params
    float sx = scale[idx * 2 + 0];
    float sy = scale[idx * 2 + 1];
    float theta = rotation[idx];
    float c = cosf(theta), s = sinf(theta);
    float sx2 = sx * sx, sy2 = sy * sy;

    // Covariance and inverse
    float cov00 = c*c*sx2 + s*s*sy2;
    float cov01 = c*s*(sx2 - sy2);
    float cov10 = cov01;
    float cov11 = s*s*sx2 + c*c*sy2;
    float det = cov00 * cov11 - cov01 * cov10;
    float inv_det = 1.0f / (det + 1e-6f);
    float inv00 =  cov11 * inv_det;
    float inv01 = -cov01 * inv_det;
    float inv10 = -cov10 * inv_det;
    float inv11 =  cov00 * inv_det;

    // Accumulators
    float d_scale_x = 0.0f;
    float d_scale_y = 0.0f;
    float d_theta   = 0.0f;
    float d_color[32];  // assume C <= 32
    #pragma unroll
    for (int i = 0; i < 32; ++i) d_color[i] = 0.0f;

    // Loop over grid
    for (int y = 0; y < K; ++y) {
        for (int x = 0; x < K; ++x) {
            int gi = (y * K + x) * 2;
            float gx = grid[gi + 0];
            float gy = grid[gi + 1];

            // Gaussian at origin: u = (gx, gy)
            float zx = inv00 * gx + inv01 * gy;
            float zy = inv10 * gx + inv11 * gy;
            float z  = zx * gx + zy * gy;
            float norm = 1.0f / (2.0f * PI * sqrtf(det + 1e-6f));
            float g = norm * expf(-0.5f * z);

            for (int c_idx = 0; c_idx < C; ++c_idx) {
                float maxv = max_vals[idx * C + c_idx] + 1e-6f;
                float inv_max = 1.0f / maxv;
                float g_norm = g * inv_max;

                int out_idx = ((((b * N + n) * C + c_idx) * K + y) * K + x);
                float grad_out_val = grad_output[out_idx];
                float color = colors[idx * C + c_idx];

                // color gradient
                d_color[c_idx] += grad_out_val * g_norm;

                // gradient through normalization and exponent
                float dG = grad_out_val * color * inv_max;
                if (g >= maxv - 1e-6f) {
                    dG -= grad_out_val * color * g_norm * inv_max;
                }
                float dZ = dG * (-0.5f) * g;

                // v = invCov * u
                float v0 = zx;
                float v1 = zy;
                // rotation directions
                float dot0 = v0 * c + v1 * s;    // R_{:0}^T * v
                float dot1 = -v0 * s + v1 * c;   // R_{:1}^T * v

                // gradient w.r.t. sx, sy, theta
                d_scale_x += -dZ * 2.0f * sx * dot0 * dot0;
                d_scale_y += -dZ * 2.0f * sy * dot1 * dot1;
                d_theta   += -dZ * 2.0f * (sx2 - sy2) * v0 * v1;
            }
        }
    }

    // Atomic add to output gradients
    for (int c_idx = 0; c_idx < C; ++c_idx) {
        atomicAdd(&grad_colors[idx * C + c_idx], d_color[c_idx]);
    }
    atomicAdd(&grad_scale[idx * 2 + 0], d_scale_x);
    atomicAdd(&grad_scale[idx * 2 + 1], d_scale_y);
    atomicAdd(&grad_rotation[idx],    d_theta);
    // grad_coords remains zero (translation grad handled by grid_sample)
}

// Launcher
extern "C" void predgs_backward_launcher(
    torch::Tensor coords,
    torch::Tensor scale,
    torch::Tensor rotation,
    torch::Tensor grid,
    torch::Tensor colors,
    torch::Tensor grad_output,
    torch::Tensor max_vals,
    torch::Tensor grad_coords,
    torch::Tensor grad_scale,
    torch::Tensor grad_rotation,
    torch::Tensor grad_colors
) {
    const int BT = coords.size(0);
    const int N  = coords.size(1);
    const int C  = colors.size(2);
    const int K  = grid.size(0);

    // Zero gradients
    grad_coords.zero_();
    grad_scale.zero_();
    grad_rotation.zero_();
    grad_colors.zero_();

    dim3 blocks(BT, N);
        // Use single thread per block for correct gradients
    dim3 threads(1);
    predgs_backward_kernel<<<blocks, threads>>>(
        coords.data_ptr<float>(),
        scale.data_ptr<float>(),
        rotation.data_ptr<float>(),
        grid.data_ptr<float>(),
        colors.data_ptr<float>(),
        grad_output.data_ptr<float>(),
        max_vals.data_ptr<float>(),
        grad_coords.data_ptr<float>(),
        grad_scale.data_ptr<float>(),
        grad_rotation.data_ptr<float>(),
        grad_colors.data_ptr<float>(),
        BT, N, C, K
    );
}

// #include <torch/extension.h>
// #include <cuda.h>
// #include <cuda_runtime.h>
// #include <math.h>

// #define THREADS_PER_BLOCK 256
// #define PI 3.14159265358979323846f

// // Backward kernel: compute gradients of scale, rotation, colors
// __global__ void predgs_backward_kernel(
//     const float* __restrict__ coords,       // (BT, N, 2) unused
//     const float* __restrict__ scale,        // (BT, N, 2)
//     const float* __restrict__ rotation,     // (BT, N)
//     const float* __restrict__ grid,         // (K, K, 2)
//     const float* __restrict__ colors,       // (BT, N, C)
//     const float* __restrict__ grad_output,  // (BT*N*C*K*K)
//     const float* __restrict__ max_vals,     // (BT*N*C)
//     float* __restrict__ grad_coords,        // (BT, N, 2) unused
//     float* __restrict__ grad_scale,         // (BT, N, 2)
//     float* __restrict__ grad_rotation,      // (BT, N)
//     float* __restrict__ grad_colors,        // (BT, N, C)
//     int BT, int N, int C, int K
// ) {
//     int b = blockIdx.x;
//     int n = blockIdx.y;
//     int idx = b * N + n;

//     // Load forward params
//     float sx = scale[idx * 2 + 0];
//     float sy = scale[idx * 2 + 1];
//     float theta = rotation[idx];
//     float c = cosf(theta), s = sinf(theta);
//     float sx2 = sx * sx, sy2 = sy * sy;

//     // Covariance and inverse
//     float cov00 = c*c*sx2 + s*s*sy2;
//     float cov01 = c*s*(sx2 - sy2);
//     float cov10 = cov01;
//     float cov11 = s*s*sx2 + c*c*sy2;
//     float det = cov00 * cov11 - cov01 * cov10;
//     float inv_det = 1.0f / (det + 1e-6f);
//     float inv00 =  cov11 * inv_det;
//     float inv01 = -cov01 * inv_det;
//     float inv10 = -cov10 * inv_det;
//     float inv11 =  cov00 * inv_det;

//     // Accumulators
//     float d_scale_x = 0.0f;
//     float d_scale_y = 0.0f;
//     float d_theta   = 0.0f;
//     float d_color[32];  // assume C <= 32
//     #pragma unroll
//     for (int i = 0; i < 32; ++i) d_color[i] = 0.0f;

//     // Loop over grid
//     for (int y = 0; y < K; ++y) {
//         for (int x = 0; x < K; ++x) {
//             int gi = (y * K + x) * 2;
//             float gx = grid[gi + 0];
//             float gy = grid[gi + 1];

//             // Gaussian at origin: u = (gx, gy)
//             float zx = inv00 * gx + inv01 * gy;
//             float zy = inv10 * gx + inv11 * gy;
//             float z  = zx * gx + zy * gy;
//             float norm = 1.0f / (2.0f * PI * sqrtf(det + 1e-6f));
//             float g = norm * expf(-0.5f * z);

//             for (int c_idx = 0; c_idx < C; ++c_idx) {
//                 float maxv = max_vals[idx * C + c_idx] + 1e-6f;
//                 float inv_max = 1.0f / maxv;
//                 float g_norm = g * inv_max;

//                 int out_idx = ((((b * N + n) * C + c_idx) * K + y) * K + x);
//                 float grad_out_val = grad_output[out_idx];
//                 float color = colors[idx * C + c_idx];

//                 // color gradient
//                 d_color[c_idx] += grad_out_val * g_norm;

//                 // gradient through normalization and exponent
//                 float dG = grad_out_val * color * inv_max;
//                 if (g >= maxv - 1e-6f) {
//                     dG -= grad_out_val * color * g_norm * inv_max;
//                 }
//                 float dZ = dG * (-0.5f) * g;

//                 // v = invCov * u
//                 float v0 = zx;
//                 float v1 = zy;
//                 // rotation directions
//                 float dot0 = v0 * c + v1 * s;    // R_{:0}^T * v
//                 float dot1 = -v0 * s + v1 * c;   // R_{:1}^T * v

//                 // gradient w.r.t. sx, sy, theta
//                 d_scale_x += -dZ * 2.0f * sx * dot0 * dot0;
//                 d_scale_y += -dZ * 2.0f * sy * dot1 * dot1;
//                 d_theta   += -dZ * 2.0f * (sx2 - sy2) * v0 * v1;
//             }
//         }
//     }

//     // Atomic add to output gradients
//     for (int c_idx = 0; c_idx < C; ++c_idx) {
//         atomicAdd(&grad_colors[idx * C + c_idx], d_color[c_idx]);
//     }
//     atomicAdd(&grad_scale[idx * 2 + 0], d_scale_x);
//     atomicAdd(&grad_scale[idx * 2 + 1], d_scale_y);
//     atomicAdd(&grad_rotation[idx],    d_theta);
//     // grad_coords remains zero (translation grad handled by grid_sample)
// }

// // Launcher
// extern "C" void predgs_backward_launcher(
//     torch::Tensor coords,
//     torch::Tensor scale,
//     torch::Tensor rotation,
//     torch::Tensor grid,
//     torch::Tensor colors,
//     torch::Tensor grad_output,
//     torch::Tensor max_vals,
//     torch::Tensor grad_coords,
//     torch::Tensor grad_scale,
//     torch::Tensor grad_rotation,
//     torch::Tensor grad_colors
// ) {
//     const int BT = coords.size(0);
//     const int N  = coords.size(1);
//     const int C  = colors.size(2);
//     const int K  = grid.size(0);

//     // Zero gradients
//     grad_coords.zero_();
//     grad_scale.zero_();
//     grad_rotation.zero_();
//     grad_colors.zero_();

//     dim3 blocks(BT, N);
//     dim3 threads(THREADS_PER_BLOCK);
//     predgs_backward_kernel<<<blocks, threads>>>(
//         coords.data_ptr<float>(),
//         scale.data_ptr<float>(),
//         rotation.data_ptr<float>(),
//         grid.data_ptr<float>(),
//         colors.data_ptr<float>(),
//         grad_output.data_ptr<float>(),
//         max_vals.data_ptr<float>(),
//         grad_coords.data_ptr<float>(),
//         grad_scale.data_ptr<float>(),
//         grad_rotation.data_ptr<float>(),
//         grad_colors.data_ptr<float>(),
//         BT, N, C, K
//     );
// }


// #include <torch/extension.h>
// #include <cuda.h>
// #include <cuda_runtime.h>
// #include <math.h>

// #define THREADS_PER_BLOCK 256
// #define PI 3.14159265358979323846f

// __global__ void predgs_backward_kernel(
//     const float* __restrict__ coords,
//     const float* __restrict__ scale,
//     const float* __restrict__ rotation,
//     const float* __restrict__ grid,
//     const float* __restrict__ colors,
//     const float* __restrict__ grad_output,
//     const float* __restrict__ max_vals,
//     float* __restrict__ grad_coords,
//     float* __restrict__ grad_scale,
//     float* __restrict__ grad_rotation,
//     float* __restrict__ grad_colors,
//     int BT, int N, int C, int K
// ) {
//     int b = blockIdx.x;
//     int n = blockIdx.y;
//     int idx = b * N + n;

//     float cx = coords[idx * 2 + 0];
//     float cy = coords[idx * 2 + 1];
//     float sx = scale[idx * 2 + 0];
//     float sy = scale[idx * 2 + 1];
//     float theta = rotation[idx];
//     float max_val = max_vals[idx * C + 0]; // assumes same for all C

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

//     for (int c_idx = 0; c_idx < C; ++c_idx) {
//         for (int y = 0; y < K; ++y) {
//             for (int x = 0; x < K; ++x) {
//                 int g_idx = (y * K + x) * 2;
//                 float gx = grid[g_idx + 0];
//                 float gy = grid[g_idx + 1];

//                 float dx = gx - cx;
//                 float dy = gy - cy;

//                 float zx = inv00 * dx + inv01 * dy;
//                 float zy = inv10 * dx + inv11 * dy;
//                 float z = zx * dx + zy * dy;

//                 float norm = 1.0f / (2.0f * PI * sqrtf(det + 1e-6f));
//                 float g = norm * expf(-0.5f * z);
//                 float g_norm = g / (max_val + 1e-6f);

//                 int out_idx = ((((b * N + n) * C + c_idx) * K + y) * K + x);
//                 float grad_out = grad_output[out_idx];

//                 float color = colors[((b * N + n) * C) + c_idx];
//                 float val = g_norm * color;

//                 atomicAdd(&grad_colors[((b * N + n) * C) + c_idx], g_norm * grad_out);

//                 float dG = grad_out * color / (max_val + 1e-6f);
//                 if (fabs(g - max_val) < 1e-6f) {
//                     dG += -grad_out * val / ((max_val + 1e-6f) * (max_val + 1e-6f));
//                 }

//                 float dZ = dG * (-0.5f) * g;

//                 float d_dx = dZ * (inv00 * 2 * dx + inv01 * 2 * dy);
//                 float d_dy = dZ * (inv10 * 2 * dx + inv11 * 2 * dy);

//                 atomicAdd(&grad_coords[idx * 2 + 0], -d_dx);
//                 atomicAdd(&grad_coords[idx * 2 + 1], -d_dy);

//                 float d_sx = dZ * 2 * sx * (c * c * inv00 + c * s * inv01);
//                 float d_sy = dZ * 2 * sy * (s * s * inv11 + c * s * inv10);

//                 atomicAdd(&grad_scale[idx * 2 + 0], d_sx);
//                 atomicAdd(&grad_scale[idx * 2 + 1], d_sy);

//                 float d_theta = dZ * (sx2 - sy2) * c * s;
//                 atomicAdd(&grad_rotation[idx], d_theta);
//             }
//         }
//     }
// }

// extern "C" void predgs_backward_launcher(
//     torch::Tensor coords,
//     torch::Tensor scale,
//     torch::Tensor rotation,
//     torch::Tensor grid,
//     torch::Tensor colors,
//     torch::Tensor grad_output,
//     torch::Tensor max_vals,
//     torch::Tensor grad_coords,
//     torch::Tensor grad_scale,
//     torch::Tensor grad_rotation,
//     torch::Tensor grad_colors
// ) {
//     const int BT = coords.size(0);
//     const int N = coords.size(1);
//     const int K = grid.size(0);
//     const int C = colors.size(2);

//     dim3 blocks(BT, N);
//     dim3 threads(1, 1, 1);  // Not using thread parallelism in kernel

//     predgs_backward_kernel<<<blocks, threads>>>(
//         coords.data_ptr<float>(),
//         scale.data_ptr<float>(),
//         rotation.data_ptr<float>(),
//         grid.data_ptr<float>(),
//         colors.data_ptr<float>(),
//         grad_output.data_ptr<float>(),
//         max_vals.data_ptr<float>(),
//         grad_coords.data_ptr<float>(),
//         grad_scale.data_ptr<float>(),
//         grad_rotation.data_ptr<float>(),
//         grad_colors.data_ptr<float>(),
//         BT, N, C, K
//     );
// }
