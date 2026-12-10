#!/usr/bin/env bash
# Thor tela v0.5.1 (MiniMax-H3 视频+音频生成引擎) serve 包装 — 固化/幂等
# 2026-12-08 固化自板上实际运行进程 /proc/407552/cmdline + 父进程环境实测：
#   cd <board-data>/tela && PATH=tools H3_CODEC_FFMPEG=tools/ffmpeg-7.0.2
#   LD_LIBRARY_PATH=tela/lib:deploy/cu13/cu135lib:deploy/cu13/compat135 ./tela serve ...
# 由 thor-tela-h3.service 调用 (Type=simple, Restart=on-failure)。
# 母本放 <board-data>/tela/（持久层），断电后由 restore_overlay.sh 重装 unit + 拉起。
set -euo pipefail

TELA_ROOT=<board-data>/tela
MODELS="$TELA_ROOT/models"
CHECKPOINT=minimax_h3_fl2va_pruned_int8_convrot.safetensors
LORA=minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors
TOKENIZER="$TELA_ROOT/tokenizer"

# 三件套环境变量（缺一即加载/解码失败，值从实际运行进程实测取得，勿手改）
export PATH="$TELA_ROOT/tools:$PATH"
export H3_CODEC_FFMPEG="$TELA_ROOT/tools/ffmpeg-7.0.2"
export LD_LIBRARY_PATH="$TELA_ROOT/lib:<board-data>/deploy/cu13/cu135lib:<board-data>/deploy/cu13/compat135"

cd "$TELA_ROOT"
exec ./tela serve \
  --models "$MODELS" \
  --checkpoint "$CHECKPOINT" \
  --lora "$LORA" \
  --quant dit=int8 --quant attn=fp8 --quant text=int8 \
  --spark off --cuda-graph on --preload-codecs off \
  --tokenizer "$TOKENIZER" \
  --listen 0.0.0.0:8765
