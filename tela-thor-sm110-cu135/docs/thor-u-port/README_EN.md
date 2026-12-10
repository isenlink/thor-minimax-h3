# Minimax-H3-Tela-Thor-U

[中文](README.md) | [English](README_EN.md)

High-precision, full-`tcgen05` port and optimization of **[sfumato-ai/tela](https://github.com/sfumato-ai/tela)** (bare-metal C++20/CUDA engine for MiniMax-H3 joint audio-video generation) for **Automotive Thor-U (`sm_110` · 58 GiB Unified Memory · CUDA 13.0+)**.

> **Zero INT4 · Zero Sparse Approximation · Zero Quality Compromise**: Runs **100% pure INT8 weights** (DiT INT8 + Qwen3-VL 32B INT8 / BF16 Embed + Video VAE INT8 + Audio VAE FP32) paired with **100% exact full-dense BF16 Attention**, generating a **5.17 s (124 frames) `768×448` 24fps H.264 video with 32kHz stereo audio** in **`52.16 s`** (`10.1 s` per output second) on a single Automotive Thor-U board.

---

## Headline Benchmarks (Single Automotive Thor-U)

Workload: **`768×448` · 124 frames (5.17 s) · 24fps H.264 Video + 32kHz Stereo AAC Audio · 8-step Turbo LoRA · Brand-New Prompt**

| Configuration | Precision & Attention | Text Encode (32B) | DiT (8 Steps) | VAE Decode | **Total (New Prompt)** | Speedup | Peak Temp (GPU / TJ) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ComfyUI + CUDA 13 FP8 (`768×432`) | FP8 DiT + NVFP4 TE | ~30 s | 95.0 s (`11.89 s/step`) | ~18 s | 143.21 s | 1.00× | 50.7 °C / 55.1 °C |
| Stock `tela` v0.5.1 port (`768×448`) | INT8 DiT + FP8 Dense (`mma.sync`) | 11.88 s | 132.37 s (`16.55 s/step`) | 12.33 s | 157.01 s | 0.91× | 41.2 °C / 41.2 °C |
| + cuDNN 9.20 `tcgen05` BF16 Attn | INT8 DiT + **Full BF16 `tcgen05`** | 11.89 s | 76.48 s (`9.56 s/step`) | 10.80 s | 99.60 s | 1.44× | 58.2 °C / 57.6 °C |
| + `cuBLASLt` `tcgen05` INT8 Linear | **Full `tcgen05` (Linear + Attn)** | 11.94 s | 61.88 s (`7.74 s/step`) | 8.40 s | 82.66 s | 1.73× | 58.4 °C / 58.7 °C |
| **This Repo (Final)** | **Pure INT8 + Full BF16 `tcgen05` + Fused SwiGLU-ConvRot + 50/50 TE Resident** | **0.30 s** | **43.04 s (`5.38 s/step`)** | **8.41 s** | **52.16 s** | **2.75×** (**3.01×** vs stock `tela`) | **52.3 °C / 52.9 °C** |

### Key Highlights
- **⚡ 2.75× End-to-End Speedup (3.01× vs stock `tela` Dense)**: Drops 5.17 s audio-video generation from `143.21 s` down to **`52.16 s`** — while rendering +3.7% more pixels (`768×448` vs `768×432`) and upgrading the 32B text encoder from NVFP4 to **pure INT8**.
- **🧠 `0.30 s` (`300 ms`) Qwen3-VL 32B Pure INT8 Text Encoding (40× Faster)**: By tuning the Automotive Thor-U 2 MiB HugePages GPU pool to **51.0 GiB (`nr_hugepages=26112`)** and adding an **Elastic GPU-Resident Layer Cache**, both DiT (50/50 blocks, 21.0 GiB) and Qwen3-VL 32B (50/50 layers, 23.8 GiB) stay resident in GPU VRAM simultaneously with `5.0 GiB` headroom.
- **🚀 Full Blackwell `sm_110` `tcgen05` Tensor Cores on Both Linear & Attention**:
  - **Attention**: Zero-copy in-place QK-Norm + RoPE feeding cuDNN 9.20 `tcgen05` pure BF16 full-dense SDPA (**150.4 TFLOPS**, `0` extra workspace), unlocking full 7-step CUDA Graph replay (`cuda_graph=ON(replays=7)`) with higher precision than FP8/sparse attention.
  - **Linear**: Replaces CUTLASS 2.x `sm_80` (`mma.sync`) INT8 GEMMs with CUDA 13 `cuBLASLt` native `sm_110` `tcgen05` (**228–260 TOPS**), plus a **fused `FC1 SwiGLU + FC2 ConvRot-256 + INT8 Quantize`** epilogue kernel that eliminates ~246 GB of intermediate BF16 DRAM traffic across 400 blocks, cutting DiT 8-step latency to **`43.04 s`**.
- **🛡️ Zero OOM, Persistent Service, Cool Thermals**: Fixes an upstream destructor bug (`~h3_engine()` calling `free_vram()` → parking 21 GB DiT to Host RAM on unified-memory boards). Auto-evicts tail TE cache layers via `cudaFree` (never parking to Host RAM) when high-res (1080p) or Ref2V requires larger activation arenas. Sustained peak thermals stay at **`52.3 °C` GPU / `52.9 °C` TJ**.

---

## Target Hardware & Prerequisites

- **Target Device**: **Automotive Thor-U** (NVIDIA DRIVE Thor-U, `aarch64`, Blackwell `sm_110`, 58 GiB Unified Memory)
- **Software Stack**:
  - CUDA **13.0+** (`libcublasLt.so.13`, `libnvrtc.so`)
  - cuDNN **9.20+** (`libcudnn.so.9` + `cudnn_frontend` headers with `sm_110` `tcgen05` SDPA support)
  - CMake 3.31+, Ninja, g++ 13+, `ffmpeg` / `ffprobe`

---

## Repository Layout

```text
.
├── README.md                                  # Chinese documentation
├── README_EN.md                               # English documentation
├── patches/
│   └── tela-v0.5.1-thor-u-tcgen05.patch       # Clean unified patch against sfumato-ai/tela v0.5.1
├── src_overlay/                               # All 13 modified/added C++/CUDA files for direct browsing
├── scripts/
│   ├── setup_hugepages.sh                     # Live-tune Thor-U GPU pool to 51.0 GiB (26112 x 2MiB)
│   └── build_thor_u.sh                        # Clone tela v0.5.1, apply patch, and build for sm_110
└── systemd/
    ├── thor-hugepages.service                 # Persist 51.0 GiB GPU HugePages on boot
    └── tela-h3-int8.service                   # Persistent HTTP server unit (port 8765)
```

---

## Quick Start

### 1. Place Pure INT8 Model Weights
```text
/workspace/models/h3_int8/
├── diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors
├── text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
├── vae/minimax_h3_video_vae_fp16.safetensors
├── vae/minimax_h3_video_vae_int8_convrot.safetensors
├── vae/minimax_h3_audio_vae_fp32.safetensors
└── loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors
```

### 2. Tune HugePages GPU Pool to 51.0 GiB (No Reboot Required)
```bash
sudo bash scripts/setup_hugepages.sh 26112
```

### 3. Build `tela` for `sm_110`
```bash
bash scripts/build_thor_u.sh
```

### 4. Start Persistent Server & Call OpenAI-Compatible API
```bash
sudo cp systemd/thor-hugepages.service systemd/tela-h3-int8.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now thor-hugepages.service tela-h3-int8.service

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

## License & Credits

- Built on top of [sfumato-ai/tela](https://github.com/sfumato-ai/tela) (`v0.5.1`).
- Patches, scripts, and documentation in this repository are released under the [MIT License](LICENSE). Model weights remain subject to MiniMax-H3's official license.
