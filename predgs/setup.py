from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# NOTE: the pip distribution is named 'predgs_cuda' to avoid clashing with
# the top-level 'PredGS' framework package (pip names are case-insensitive),
# but the importable CUDA module is still `import predgs`.
setup(
    name='predgs_cuda',
    version='1.0.0',
    ext_modules=[
        CUDAExtension(
            name='predgs',
            sources=[
                'predgs_binding.cpp',
                'predgs_forward.cu',
                'predgs_backward.cu',
            ],
            extra_compile_args={
                'cxx': ['-std=c++17'],
                'nvcc': ['-O3', '--use_fast_math', '-std=c++17'],
            },
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)