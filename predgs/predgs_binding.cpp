#include <torch/extension.h>
#include <vector>

// CUDA launcher declarations
extern "C" void predgs_forward_launcher(
    torch::Tensor coords,      // [BT, N, 2]
    torch::Tensor scale,       // [BT, N, 2]
    torch::Tensor rotation,    // [BT, N]
    torch::Tensor grid,        // [K, K, 2]
    torch::Tensor colors,      // [BT, N, C]
    torch::Tensor output,      // [BT, N, C, K, K]
    torch::Tensor max_vals     // [BT, N, C]
);

extern "C" void predgs_backward_launcher(
    torch::Tensor coords,       // [BT, N, 2]
    torch::Tensor scale,        // [BT, N, 2]
    torch::Tensor rotation,     // [BT, N]
    torch::Tensor grid,         // [K, K, 2]
    torch::Tensor colors,       // [BT, N, C]
    torch::Tensor grad_output,  // [BT, N, C, K, K]
    torch::Tensor max_vals,     // [BT, N, C]
    torch::Tensor grad_coords,  // [BT, N, 2]
    torch::Tensor grad_scale,   // [BT, N, 2]
    torch::Tensor grad_rotation,// [BT, N]
    torch::Tensor grad_colors   // [BT, N, C]
);

// Python binding: forward
std::vector<torch::Tensor> forward(
    torch::Tensor coords,      // [BT, N, 2]
    torch::Tensor scale,       // [BT, N, 2]
    torch::Tensor rotation,    // [BT, N]
    torch::Tensor grid,        // [K, K, 2]
    torch::Tensor colors       // [BT, N, C]
) {
    TORCH_CHECK(coords.is_cuda(), "coords must be a CUDA tensor");
    TORCH_CHECK(scale.is_cuda(), "scale must be a CUDA tensor");
    TORCH_CHECK(rotation.is_cuda(), "rotation must be a CUDA tensor");
    TORCH_CHECK(grid.is_cuda(), "grid must be a CUDA tensor");
    TORCH_CHECK(colors.is_cuda(), "colors must be a CUDA tensor");

    int64_t BT = coords.size(0);
    int64_t N  = coords.size(1);
    int64_t C  = colors.size(2);
    int64_t K  = grid.size(0);

    auto output   = torch::zeros({BT, N, C, K, K}, coords.options());
    auto max_vals = torch::zeros({BT, N, C}, coords.options());

    predgs_forward_launcher(
        coords, scale, rotation, grid, colors,
        output, max_vals
    );

    return {output, max_vals};
}

// Python binding: backward
std::vector<torch::Tensor> backward(
    torch::Tensor coords,       // [BT, N, 2]
    torch::Tensor scale,        // [BT, N, 2]
    torch::Tensor rotation,     // [BT, N]
    torch::Tensor grid,         // [K, K, 2]
    torch::Tensor colors,       // [BT, N, C]
    torch::Tensor grad_output,  // [BT, N, C, K, K]
    torch::Tensor max_vals      // [BT, N, C]
) {
    TORCH_CHECK(coords.is_cuda(),       "coords must be a CUDA tensor");
    TORCH_CHECK(scale.is_cuda(),        "scale must be a CUDA tensor");
    TORCH_CHECK(rotation.is_cuda(),     "rotation must be a CUDA tensor");
    TORCH_CHECK(grid.is_cuda(),         "grid must be a CUDA tensor");
    TORCH_CHECK(colors.is_cuda(),       "colors must be a CUDA tensor");
    TORCH_CHECK(grad_output.is_cuda(),  "grad_output must be a CUDA tensor");
    TORCH_CHECK(max_vals.is_cuda(),     "max_vals must be a CUDA tensor");

    auto grad_coords   = torch::zeros_like(coords);
    auto grad_scale    = torch::zeros_like(scale);
    auto grad_rotation = torch::zeros_like(rotation);
    auto grad_colors   = torch::zeros_like(colors);

    predgs_backward_launcher(
        coords, scale, rotation, grid, colors,
        grad_output, max_vals,
        grad_coords, grad_scale, grad_rotation, grad_colors
    );

    return {grad_coords, grad_scale, grad_rotation, grad_colors};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward,   "Gaussian Renderer forward (CUDA)");
    m.def("backward", &backward, "Gaussian Renderer backward (CUDA)");
}

// #include <torch/extension.h>
// #include <vector>

// // forward / backward CUDA launcher 声明
// extern "C" void predgs_forward_launcher(
//     torch::Tensor coords,      // [BT, N, 2]
//     torch::Tensor scale,       // [BT, N, 2]
//     torch::Tensor rotation,    // [BT, N]
//     torch::Tensor grid,        // [K, K, 2]
//     torch::Tensor colors,      // [BT, N, C]
//     torch::Tensor output,      // [BT, N, C, K, K]
//     torch::Tensor max_vals     // [BT, N, 1, 1]  或展开为 [BT*N*C]
// );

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
// );

// // Python binding: forward
// std::vector<torch::Tensor> forward(
//     torch::Tensor coords,      // [BT, N, 2]
//     torch::Tensor scale,       // [BT, N, 2]
//     torch::Tensor rotation,    // [BT, N]
//     torch::Tensor grid,        // [K, K, 2]
//     torch::Tensor colors       // [BT, N, C]
// ) {
//     TORCH_CHECK(coords.is_cuda(), "coords must be CUDA tensor");
//     TORCH_CHECK(scale.is_cuda(), "scale must be CUDA tensor");
//     TORCH_CHECK(rotation.is_cuda(), "rotation must be CUDA tensor");
//     TORCH_CHECK(grid.is_cuda(), "grid must be CUDA tensor");
//     TORCH_CHECK(colors.is_cuda(), "colors must be CUDA tensor");

//     int BT = coords.size(0);
//     int N = coords.size(1);
//     int C = colors.size(2);
//     int K = grid.size(0);

//     auto output = torch::zeros({BT, N, C, K, K}, coords.options());
//     auto max_vals = torch::zeros({BT, N}, coords.options());

//     predgs_forward_launcher(coords, scale, rotation, grid, colors, output, max_vals);

//     return {output, max_vals};
// }

// // Python binding: backward
// std::vector<torch::Tensor> backward(
//     torch::Tensor grad_output, // [BT, N, C, K, K]
//     torch::Tensor coords,
//     torch::Tensor scale,
//     torch::Tensor rotation,
//     torch::Tensor grid,
//     torch::Tensor colors,
//     torch::Tensor max_vals     // [BT, N]
// ) {
//     TORCH_CHECK(grad_output.is_cuda(), "grad_output must be CUDA tensor");

//     auto grad_coords = torch::zeros_like(coords);       // [BT, N, 2]
//     auto grad_scale = torch::zeros_like(scale);         // [BT, N, 2]
//     auto grad_rotation = torch::zeros_like(rotation);   // [BT, N]
//     auto grad_colors = torch::zeros_like(colors);       // [BT, N, C]

//     predgs_backward_launcher(
//         coords, scale, rotation, grid, colors, grad_output, max_vals,
//         grad_coords, grad_scale, grad_rotation, grad_colors
//     );

//     return {grad_coords, grad_scale, grad_rotation, grad_colors};
// }

// // pybind
// PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
//     m.def("forward", &forward, "Gaussian Renderer forward (CUDA)");
//     m.def("backward", &backward, "Gaussian Renderer backward (CUDA)");
// }