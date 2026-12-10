# <build-host>(x86_64) → Thor(<BOARD-IP>, aarch64, sm_110) 交叉工具链 — CUDA 13.5 统一栈版
# 2026-12-09 <requester>指令：tela 用 13.5 nvcc 重编，与 pico 线工具链统一。
# 与 cross-toolchain.cmake（13.1 版，12-08 验收件）仅两处差异：
#   ① CMAKE_CUDA_COMPILER → 13.5.37 wheel nvcc（pico 线同款，已实测可编 sm_110a）
#   ② CUDAToolkit_ROOT → cu135-toolkit 树（include=13.5.37 头+cuBLAS 13.10.0.20 三头覆盖；
#      lib=cu135lib cudart 13.5.37/cublas·cublasLt 13.10.0.20 + aarch64 nvrtc 13.2.86）
# 其余逐行与 13.1 版一致（步骤不许改序——pico 手册 §9 纪律）。
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)
set(CMAKE_C_COMPILER /usr/bin/aarch64-linux-gnu-gcc-13)
set(CMAKE_CXX_COMPILER /usr/bin/aarch64-linux-gnu-g++-13)
set(CMAKE_CUDA_COMPILER <build-host>/vllm034-validation-20261119-a/lib/python3.12/site-packages/nvidia/cu13/bin/nvcc)
set(CMAKE_CUDA_HOST_COMPILER /usr/bin/aarch64-linux-gnu-g++-13)
set(CMAKE_CUDA_ARCHITECTURES 110)
# -I 覆盖（pico 手册 §3.2.1 先例）：FindCUDAToolkit 实测把 include 解析到 wheel 自带
# cublas 13.1.1.3 头；用 -I 钉到与运行库同版的 13.10.0.20 三头（nvcc -E 实证优先）
set(CMAKE_CUDA_FLAGS "-allow-unsupported-compiler -cudart=shared -I<build-host>/tela-thor-u-20261207/cu135-toolkit/targets/aarch64-linux/include")
set(CUDAToolkit_ROOT <build-host>/tela-thor-u-20261207/cu135-toolkit)
