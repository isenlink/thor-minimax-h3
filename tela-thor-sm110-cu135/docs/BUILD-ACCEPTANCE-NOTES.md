# v0.5.1-cu135-thor — tela 用 13.5 nvcc 重编 + 部署验收（2026-12-09）

> 指令：<requester> 2026-12-09「把 tela 也用 13.5 nvcc 重编一遍求'工具链整齐'……只需要跑验收就可以」。
> 结论：**验收通过，13.5 二进制已上岗 Thor**。旧件备份在板，随时可回滚。

## 一、构建（<build-host> 交叉，<build-host>/tela-thor-u-20261207）

- 工具链：`cross-toolchain-cu135.cmake` — nvcc 13.5.37（wheel，与 pico 线同款）+ aarch64-linux-gnu-gcc/g++-13 + `sm_110` + `-cudart=shared`；相对 13.1 版仅改 `CMAKE_CUDA_COMPILER` / `CUDAToolkit_ROOT` 两处（+必要修正 `-I`，见下）。
- **坑①（CCCL 硬失败）**：vllm034 wheel 为混装（nvcc/crt=13.5.37 + cuda-toolkit 头=13.0.3/runtime 13.0.96 + cccl=13.3.5）。tela 的 `convolve.cu` 经 cutlass 引入 CCCL，`cuda_toolkit.h:41` 编译器/头版本一致性检查直接 `#error`（13.1 构建因 nvcc 与头同版未触发；pico 线不走 cutlass 未触发）。
  - 修复（<requester>指令：用真 13.5 头，**不用** `CCCL_DISABLE_CTK_COMPATIBILITY_CHECK` 逃生宏）：清华镜像下载 `nvidia-cuda-runtime==13.5.37` wheel（x86 + `--platform` aarch64 各一，留 `dl-cache/`），头覆盖进 `cu135-toolkit/targets/aarch64-linux/include`，`_Static_assert(CUDART_VERSION==13050)` 探针实证 `-I` 树优先于 wheel `-isystem`。
- **坑②（cublas 头版本）**：wheel 自带 cublas 头为 13.1.1.3，与板上运行库 13.10.0.20 不一致 → 保留 pico 手册 §3.2.1 先例的 13.10.0.20 三头覆盖（`cublas_api.h` major=13/minor=10 复核过）。
- **坑③（静态库缺失）**：`libtela_w4a4.so` 裸 `-lcudart_static -lcudadevrt` 找不到 aarch64 静态库（13.1 构建靠标准 toolkit 布局被 CMake 自动加 `-L`，自定义树没有）→ 从 aarch64 runtime wheel 补 `libcudart_static.a`（成员 `ar x` + `file` 核验 = ELF ARM aarch64）+ `libcudadevrt.a`；configure 级注入 `-DCMAKE_SHARED_LINKER_FLAGS/-DCMAKE_EXE_LINKER_FLAGS="-L…/cu135-toolkit/lib"`（111 目标命中，不改源码）。
- 最终命令：
  ```
  cmake -S src/native -B build-aarch64-cu135 -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE=…/cross-toolchain-cu135.cmake -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_SHARED_LINKER_FLAGS="-L$TL" -DCMAKE_EXE_LINKER_FLAGS="-L$TL"
  ninja -C build-aarch64-cu135 -j 8   # 190/190，FAILED=0
  ```
- 产物：`build-aarch64-cu135/tela` = ELF aarch64 PIE，40.8MB，sha256 见本目录 `MANIFEST.sha256`（前缀 `1e0712f7…`）；`readelf -d` NEEDED 与旧件完全一致（libcudart.so.13 / libcublasLt.so.13 / libcudnn.so.9 / libnvrtc.so.13），板上 LD 路径全可解析。`libtela_w4a4.so` / `libh3.so` 同批产出，按 12-08 形态**不上板**。

## 二、部署（Thor，`deploy-cu135-thor.sh`）

- 旧件备份：`<board-data>/tela/tela.bak-b48d415b-13.1`（全串 `b48d415b6bb46838801391a18b0352bbb9a09908303421252ba398649d5e9d91`，与 12-08 归档一致）。
- 流程：本地终验（架构+sha256+NEEDED）→ 传板 sha256 核验一致 → 原子替换 → `systemctl restart thor-tela-h3` → **READY（ready_s=16.32）** → 归档落本目录。自动回滚未触发。
- 大页池维持 25600（sysctl 开机固化值），与基线全程同池，未碰 26112 红线。
- 回滚路径（如需）：`mv <board-data>/tela/tela.bak-b48d415b-13.1 <board-data>/tela/tela && sudo systemctl restart thor-tela-h3`。

## 三、验收（`ab_run.sh` / `ab_compare.sh`，同板同 payload 同 seed）

| 组 | payload | 旧 13.1 | 新 13.5 | 对比结果 |
|---|---|---|---|---|
| T1 小雅 I2V 141f 704×1280 | `wf-thor/seg0_payload.json` | 742s | 751s（+1.2%，噪声级） | **PSNR avg 36.79dB**（y 35.10 / min 30.52）+ ASR 双双逐字命中 + 视觉 QC 过 |
| T2 跑车 T2V 124f 768×448 | `ab-cu135/car_payload.json` | 58s | 57s | **sha256 逐位一致**（`1c85511b5651c273…`），PSNR=inf |
| T2 复现性 | 同上 | — | new2 56s | new vs new2 **逐位一致** |

- T1 ASR（FunASR paraformer-zh，12-08 同款口径）：`大 家 好 我 是 森 乐 净 水 小 雅 今 天 聊 一 个 女 生 都 关 心 的 话 题` — 新旧两版均与期望台词逐字一致。
- T1 视觉 QC（`qc-t1-ab-grid.jpg`，3 时刻×新旧左右拼格，视觉模型复核）：人物一致（脸/发型/白浴袍/浴缸场景）、无画质退化/伪影/色偏/结构崩坏、无字幕 → 过。
- T1 PSNR 36.8dB **高于** 12-08 跨板验收门槛 32.8dB；差异属数值级（同板确定性口径，与 12-08「池→cuBLAS 算法选择」结论一致）。T2V 路径跨工具链逐位一致 = 最强等价证据。
- 规格核验：T1 新件 704×1280/141f/h264+aac/5.875s；T2 768×448/124f/5.167s — 均与旧件一致。

## 四、归档清单

- 本目录：`tela`（新件）+ `MANIFEST.sha256` + `configure-cu135.log` + `build-cu135.log`（成功件）+ `build-cu135-attempt2-linkfail.log`（坑③静态库链接失败完整日志）+ `build-cu135-attempt1-cccl-fail.excerpt`（坑①CCCL失败摘录；原日志被尝试2 tee 覆盖，全文见会话历史）+ `cross-toolchain-cu135.cmake`
- `../ab-cu135/`：五组成片（t1-old/t1-new/t2-old/t2-new/t2-new2 .mp4）+ 16k 音频 + QC 帧 + 各 `.log`（含 sha256/ffprobe）+ `compare.log`
- `../dl-cache/`：nvidia-cuda-runtime 13.5.37 x86 + aarch64 wheel（文件纪律：归档不删）
- `../deploy-cu135.log`：部署全程日志（备份/传板校验/重启/READY）
