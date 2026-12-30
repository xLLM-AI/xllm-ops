import os
import glob
import torch
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension

import torch_npu
from torch_npu.utils.cpp_extension import NpuExtension

PYTORCH_NPU_INSTALL_PATH = os.path.dirname(os.path.abspath(torch_npu.__file__))
USE_NINJA = os.getenv('USE_NINJA') == '1'
BASE_DIR = os.path.dirname(os.path.realpath(__file__))

source_files = [os.path.join(BASE_DIR, "RegisterOps.cpp"),
                os.path.join(BASE_DIR, "mega_kda_ops.cpp"),
                os.path.join(BASE_DIR, "xvae_ops.cpp")]

exts = []
ext = NpuExtension(
    name="custom_ops_lib",
    sources=source_files,
    extra_compile_args = [
        '-I' + os.path.join(PYTORCH_NPU_INSTALL_PATH, "include/third_party/acl/inc"),
    ],
)
exts.append(ext)

# Keep libshmem out of the regular test module, including the Router test.
# Only the distributed EC fixtures import this optional extension.
catccos = os.getenv("CATCCOS_PATH") or os.path.join(BASE_DIR, "../../third_party/catccos")
shmem_home = os.getenv("SHMEM_HOME_PATH") or os.path.join(catccos, "3rdparty/shmem/install")
shmem = os.path.abspath(os.path.join(shmem_home, "shmem"))
if all(os.path.isfile(os.path.join(shmem, f)) for f in ("include/shmem.h", "lib/libshmem.so")):
    exts.append(NpuExtension(
        name="mega_moe_ec_test_lib",
        sources=[os.path.join(BASE_DIR, "mega_moe_ec_ops.cpp")],
        include_dirs=[
            os.path.join(PYTORCH_NPU_INSTALL_PATH, "include/third_party/acl/inc"),
            os.path.join(shmem, "include"),
            os.path.join(BASE_DIR, "../../xllm_ops/mega_moe_ec/common"),
        ],
        library_dirs=[os.path.join(shmem, "lib")],
        # The bootstrap plugins and libshmem_utils are transitive dependencies.
        runtime_library_dirs=[os.path.join(shmem, "lib")],
        extra_link_args=["-Wl,--disable-new-dtags"],
        libraries=["shmem"],
    ))

setup(
    name="custom_ops",
    version='1.0',
    keywords='custom_ops',
    ext_modules=exts,
    packages=find_packages(),
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=USE_NINJA)},
)
