# Copyright 2026 INT21 AI
# SPDX-License-Identifier: MIT

import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME


this_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(this_dir)


def _nvcc_threads():
    return ["--threads", os.getenv("NVCC_THREADS", "16")]


def _arch_flags():
    assert CUDA_HOME is not None, "CUDA_HOME is required to build flashkda"
    return ["-gencode", "arch=compute_90a,code=sm_90a"]


with open("README.md", encoding="utf-8") as readme:
    long_description = readme.read()


setup(
    name="flashkda",
    version=os.getenv("FLASHKDA_VERSION", "0.0.1"),
    description="FlashKDA-compatible SM90a Hopper CUDA/PTX package",
    long_description=long_description,
    long_description_content_type="text/markdown",
    license="MIT",
    license_files=("LICENSE",),
    python_requires=">=3.10",
    packages=["flash_kda"],
    ext_modules=[
        CUDAExtension(
            name="flashkda_C",
            sources=["csrc/flashkda_cuda.cu"],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                    "--use_fast_math",
                    "--expt-relaxed-constexpr",
                    "--expt-extended-lambda",
                    "-lineinfo",
                    "-Xptxas=-v",
                    *_nvcc_threads(),
                    *_arch_flags(),
                ],
            },
            extra_link_args=["-lcuda"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    zip_safe=False,
)
