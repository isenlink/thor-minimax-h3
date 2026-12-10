# 权重清单与 HF 坐标（板上现役 8 件，总 71,645,855,154 B ≈ 66.7 GiB）

> 本包**不含权重**（体积原因）；全部来自 HuggingFace 公开仓库，网友自拉。
> 下表每件 HF 源均已按**精确字节数逐一核验**（2026-12-10 经 hf-mirror API 对照板端 stat）。
> 权重许可归各自原主（MiniMax H3 Community License Agreement 等，见 HF 仓库页；美/欧/英/韩地区需按 HF 页指引填申请表），与 tela 软件许可（见 README-FIRST）相互独立。

## 一、部署布局（与 serve 启动参数 `--models $TELA_ROOT/models` 对应）

| models/ 下路径 | 精确字节 | 角色 | HF 来源（repo → 路径） | <build-host> 本地存档（LAN 内参考） |
|---|---|---|---|---|
| `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 20,970,379,616 (19.53G) | 视频线主 DiT（FL2VA INT8 oracle，配 `--quant dit=int8`） | `Comfy-Org/MiniMax-H3` → `diffusion_models/` ✓尺寸吻合 | `<model-lib>/MiniMax-H3/diffusion_models/` |
| `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | 27,141,342,152 (25.28G) | 文本编码器 Qwen3-VL 32B INT8（`--quant text=int8`） | `Comfy-Org/MiniMax-H3` → `text_encoders/` ✓ | `<model-lib>/MiniMax-H3/text_encoders/` |
| `diffusion_models/minimax-h3-image-int4.safetensors` | 11,785,306,586 (10.98G) | 图像线 DiT INT4（生图请求 `model` 字段热切换；配 `quant=dit=w4a8`） | `sfumato-ai/MiniMax-H3-INT4` → `dit/minimax-h3-image-int4.safetensors` ✓ | 本地无存档（仅板端）；同仓另有 fl2va/ref2va-int4 可选 |
| `vae/minimax_h3_video_vae_fp16.safetensors` | 5,207,808,496 (4.85G) | 视频 VAE FP16 | `Comfy-Org/MiniMax-H3` → `vae/` ✓ | `<model-lib>/MiniMax-H3/vae/` |
| `vae/minimax_h3_video_vae_int8_convrot.safetensors` | 2,811,065,184 (2.62G) | 视频 VAE INT8（`--quant vae-video-dec=int8` 时用） | `Comfy-Org/MiniMax-H3` → `vae/` ✓ | `<build-host>/tela-thor-u-20261207/weights-extra/vae/` |
| `loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | 1,956,193,000 (1.82G) | 8 步 Turbo LoRA（启动 `--lora`；同仓另有 4step/768p/v1.1+ 变体） | `lightx2v/Minimax-h3-Turbo` → 同名文件 ✓ | `<build-host>/tela-thor-u-20261207/weights-extra/loras/` |
| `vae/minimax_h3_image_vae_fp16.safetensors` | 1,168,505,312 (1.09G) | 图像 VAE FP16（`--image-vae auto` 亦可走 Ostris 2D VAE 消 16px 缝） | `Comfy-Org/MiniMax-H3-Image` → `vae/` ✓（或 `ostris/ostris_h3_image_vae` 同尺寸件） | `<model-lib>/MiniMax-H3-Image/vae/` |
| `vae/minimax_h3_audio_vae_fp32.safetensors` | 605,254,808 (0.56G) | 音频 VAE FP32（BigVGAN，32kHz 立体声） | `Comfy-Org/MiniMax-H3` → `vae/` ✓ | `<model-lib>/MiniMax-H3/vae/` |

另需 **tokenizer/**（4 件，11M：tokenizer.json、tokenizer_config.json、merges.txt、vocab.json）——**已含在本包 `tokenizer/`**，放 `$TELA_ROOT/tokenizer/`。

## 二、下载命令（国际线用官方 huggingface.co；国内加镜像环境变量）

```bash
export HF_ENDPOINT=https://hf-mirror.com     # 国内镜像；国际线删除此行
M=$TELA_ROOT/models                           # 例如 <board-data>/tela 换成你的持久层路径
mkdir -p $M/{diffusion_models,text_encoders,vae,loras}

# Comfy-Org 官方转换件（DiT int8 + TE + 三 VAE）
huggingface-cli download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  vae/minimax_h3_video_vae_fp16.safetensors \
  vae/minimax_h3_video_vae_int8_convrot.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors \
  --local-dir $M

# 图像线 INT4 DiT + 图像 VAE
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  dit/minimax-h3-image-int4.safetensors --local-dir $M
huggingface-cli download Comfy-Org/MiniMax-H3-Image \
  vae/minimax_h3_image_vae_fp16.safetensors --local-dir $M

# 8 步 Turbo LoRA
huggingface-cli download lightx2v/Minimax-h3-Turbo \
  minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors --local-dir $M

# 落位校正（--local-dir 会保留 repo 内子目录结构，dit/ 下的挪进 diffusion_models/）
mv -v $M/dit/minimax-h3-image-int4.safetensors $M/diffusion_models/ 2>/dev/null || true
```

## 三、核验

下载后按上表"精确字节"列逐件 `stat -c%s` 核对；任何一件不符即重拉。
图像线若只要生图不要视频，可只拉：image-int4 DiT + TE int8_convrot + image VAE + audio VAE（视频线不加载时不读其余件，但建议拉全，热切换免重下）。
