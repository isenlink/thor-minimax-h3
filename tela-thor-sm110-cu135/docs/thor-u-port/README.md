# Minimax-H3-Tela-Thor-U

[中文](README.md) | [English](README_EN.md)

面向 **车机 Thor-U（`sm_110` · 58 GiB 统一内存 · CUDA 13.0+）** 深度调优的 **[sfumato-ai/tela](https://github.com/sfumato-ai/tela)**（MiniMax-H3 裸金属 C++20/CUDA 音视频生成引擎）纯 INT8 全双通 `tcgen05` 加速方案。

> **零 INT4、零稀疏近似、零画质妥协**：全程采用 **100% 纯 INT8 权重（DiT INT8 + Qwen3-VL 32B INT8 / BF16 Embed + Video VAE INT8 + Audio VAE FP32）** + **100% 全量 BF16 Dense Attention**，在单块车机 Thor-U 上将 **5.17 秒（124 帧）`768×448` 24fps 带 32kHz 立体声音视频**的端到端生成时间压进 **`52.16 秒`**（`10.1 秒/输出秒`）。

---

## 核心性能亮点（车机 Thor-U 单板实测）

测试规格：**`768×448` · 124 帧（5.17 秒）· 24fps H.264 视频 + 32kHz 立体声 AAC 音频 · 8 步 Turbo LoRA · 全新 Prompt**

| 方案 | 精度与注意力 | 文本编码 (32B) | DiT 8 步 | VAE 解码 | **新 Prompt 总耗时** | 加速比 | 峰值温度 (GPU / TJ) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ComfyUI + CUDA 13 FP8 (`768×432`) | FP8 DiT + NVFP4 TE | ~30 s | 95.0 s (`11.89 s/步`) | ~18 s | 143.21 s | 1.00× | 50.7 °C / 55.1 °C |
| `tela` v0.5.1 原版移植 (`768×448`) | INT8 DiT + FP8 Dense (`mma.sync`) | 11.88 s | 132.37 s (`16.55 s/步`) | 12.33 s | 157.01 s | 0.91× | 41.2 °C / 41.2 °C |
| + cuDNN 9.20 `tcgen05` BF16 Attn | INT8 DiT + **全量 BF16 `tcgen05`** | 11.89 s | 76.48 s (`9.56 s/步`) | 10.80 s | 99.60 s | 1.44× | 58.2 °C / 57.6 °C |
| + `cuBLASLt` `tcgen05` INT8 Linear | **Linear + Attn 全双通 `tcgen05`** | 11.94 s | 61.88 s (`7.74 s/步`) | 8.40 s | 82.66 s | 1.73× | 58.4 °C / 58.7 °C |
| **本仓库终版（全项落地）** | **纯 INT8 + 全量 BF16 `tcgen05` + SwiGLU-ConvRot 融合 + 50/50 层 TE 常驻** | **0.30 s** | **43.04 s (`5.38 s/步`)** | **8.41 s** | **52.16 s** | **2.75×**（比原版 `tela` 快 **3.01×**） | **52.3 °C / 52.9 °C** |

### 四大硬核亮点
- **⚡ 端到端提速 2.75×（比原版 `tela` Dense 快 3.01×）**：在像素高 3.7%、且文本编码器精度从 NVFP4 提升至纯 INT8 的前提下，总耗时从 `143.21 s` 降至 **`52.16 s`**。
- **🧠 Qwen3-VL 32B 纯 INT8 文本编码仅 `0.30 s`（提速 40×）**：通过将车机 Thor-U 2 MiB HugePages 显存池优化至 **51.0 GiB（`nr_hugepages=26112`）** 并引入**弹性 GPU 显存常驻缓存**，DiT（50/50 层，21.0 GiB）与 Qwen3-VL 32B（50/50 层，23.8 GiB）可同时常驻显存，任意全新 Prompt 仅需 **300 ms**。
- **🚀 Linear + Attention 全双通 Blackwell `sm_110` `tcgen05` 张量核心**：
  - **Attention**：零拷贝直连 cuDNN 9.20 `tcgen05` 纯 BF16 全量 SDPA（实测 **150.4 TFLOPS**、0 额外 workspace），精度高于原版 FP8/稀疏，且实现 `--cuda-graph on` 全 **7 步整图回放（`replays=7`）**；
  - **Linear**：将原 CUTLASS 2.x `sm_80`（`mma.sync`）切换至 CUDA 13 `cuBLASLt` 原生 `sm_110` `tcgen05`（实测 **228–260 TOPS**），并融合 **`FC1 SwiGLU + FC2 ConvRot-256 + INT8 量化`** 为单 Kernel（省去 400 层 ~246 GB 中间激活读写），DiT 8 步压至 **`43.04 s`**。
- **🛡️ 车机统一内存零 OOM、常驻零重载、低温稳定**：修复了 `~h3_engine()` 析构强拷 21 GB DiT 回 Host RAM 触发 OOM 的上游 Bug；当后续扩展至 1080p 或参考视频（Ref2V）需要更大 Arena 时，自动从尾部 `cudaFree` 弹性释放部分 TE 缓存（绝不回拷 Host RAM）；整机满载峰值仅 **52.3 °C / 52.9 °C**。

---

## 适用硬件与环境要求

- **目标设备**：**车机 Thor-U**（NVIDIA DRIVE Thor-U，`aarch64`，Blackwell `sm_110`，58 GiB 统一内存）
- **软件环境**：
  - CUDA **13.0+**（含 `libcublasLt.so.13`、`libnvrtc.so`）
  - cuDNN **9.20+**（含 `libcudnn.so.9` 与 `cudnn_frontend` 头文件，支持 `sm_110` `tcgen05` SDPA）
  - CMake 3.31+、Ninja、g++ 13+、`ffmpeg` / `ffprobe`

---

## 仓库目录说明

```text
.
├── README.md                                  # 中文文档
├── README_EN.md                               # English Documentation
├── patches/
│   └── tela-v0.5.1-thor-u-tcgen05.patch       # 基于 sfumato-ai/tela v0.5.1 的完整精简补丁
├── src_overlay/                               # 13 个新增/修改的核心 C++/CUDA 源码（方便直接阅览）
│   └── native/
│       ├── CMakeLists.txt
│       └── src/
│           ├── engine/engine_internal.h       # 修复析构 park 21GB 到 Host RAM 的 OOM Bug
│           ├── gpu/profile.cpp                # 注册 Thor-U sm_110 为 Support::tested
│           ├── kernels/attn/cudnn_sdpa.{h,cu} # 原地 QK-Norm+RoPE + cuDNN 9.20 tcgen05 BF16 SDPA
│           ├── kernels/attn/attn.cu           # Dense Attention 接入 tcgen05 BF16 路径
│           ├── kernels/linear/int8.cu         # cuBLASLt tcgen05 INT8 GEMM + SwiGLU-ConvRot 融合
│           ├── models/h3/codecs.cpp           # 适配 Thor-U 统一内存预算与并行 VAE 预取
│           ├── models/h3/pipeline.cpp         # 高显存需求时自动弹性释放尾部 TE 显存缓存
│           ├── models/qwen3vl/qwen3vl.{h,cpp} # Qwen3-VL 32B 弹性 GPU 显存层缓存
│           └── nn/mlp.cpp                     # 接入 INT8 Fused SwiGLU-ConvRot-Quantize
├── scripts/
│   ├── setup_hugepages.sh                     # 热调整 Thor-U 显存池至 51.0 GiB (26112 x 2MiB)
│   └── build_thor_u.sh                        # 一键拉取 tela v0.5.1、打补丁并原生编译 sm_110
└── systemd/
    ├── thor-hugepages.service                 # 开机自动保留 51.0 GiB 显存池
    └── tela-h3-int8.service                   # 常驻 HTTP API 服务（端口 8765）
```

---

## 快速部署

### 1. 准备纯 INT8 模型权重
按标准目录结构放置 MiniMax-H3 官方纯 INT8 权重（不含任何 INT4 权重）：

```text
/workspace/models/h3_int8/
├── diffusion_models/
│   └── minimax_h3_fl2va_pruned_int8_convrot.safetensors        # 19.53 GiB
├── text_encoders/
│   └── qwen3vl_32b_minimax_h3_int8_convrot.safetensors         # 25.28 GiB (embed_tokens 为 BF16)
├── vae/
│   ├── minimax_h3_video_vae_fp16.safetensors                   # 4.9 GiB (编码)
│   ├── minimax_h3_video_vae_int8_convrot.safetensors           # 2.5 GiB (解码)
│   └── minimax_h3_audio_vae_fp32.safetensors                   # 578 MiB
└── loras/
    └── minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors
```

### 2. 配置 51.0 GiB 显存池（无需重启）
```bash
sudo bash scripts/setup_hugepages.sh 26112
```
如需开机持久化：
```bash
sudo cp systemd/thor-hugepages.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable thor-hugepages.service
```

### 3. 编译 `tela`（`sm_110` 原生）
```bash
bash scripts/build_thor_u.sh
```

### 4. 启动常驻服务（开机一次加载，后续零重载）
根据实际环境路径调整 `systemd/tela-h3-int8.service` 后启动：
```bash
sudo cp systemd/tela-h3-int8.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now tela-h3-int8.service
```

### 5. 调用 OpenAI 兼容视频生成 API
```bash
# 健康检查
curl http://127.0.0.1:8765/health

# 提交 5.17 秒 768x448 音视频生成任务
curl -X POST http://127.0.0.1:8765/v1/videos \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A sleek silver sports car cruising through neon-lit streets at night in light rain, wet asphalt reflections, engine purr, cinematic 24fps",
    "size": "768x448",
    "frames": 124,
    "steps": 8,
    "seed": 42
  }'
```

---

## 显存弹性分配说明（兼顾 768p / Ref2V / 1080p）

在 `51.0 GiB` GPU 显存池下：
- **L1 永久常驻（`23.4 GiB`）**：DiT INT8（50/50 层 + 融合 LoRA，`21.0 GiB`）+ `cuBLASLt` / `cuDNN` / CUDA Graph 缓冲（`2.4 GiB`）。
- **L2 弹性常驻（Qwen3-VL 32B INT8）**：
  - 常规 `≤ 768p` 文生/图生：50/50 层全常驻（`23.8 GiB`），仍留 **`5.0 GiB`** 空闲显存给采样 Arena，新 Prompt 编码 **`0.30 s`**；
  - 后续扩展 **Ref2V / 动作迁移** 或 **1080p**：`ensure_vram` 自动按需从尾部 `cudaFree` 释放部分 TE 层，为高分辨率 Arena / `qkv_chunk` 腾出 `10–15 GiB` 空间，彻底避免 OOM。

---

## 致谢与许可

- 基于开源项目 [sfumato-ai/tela](https://github.com/sfumato-ai/tela)（v0.5.1）进行车机 Thor-U 架构移植与深度优化。
- 模型权重遵循 MiniMax-H3 官方许可协议；本仓库补丁与脚本采用 [MIT License](LICENSE)。
