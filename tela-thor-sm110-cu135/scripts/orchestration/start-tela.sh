#!/bin/bash
# thor-start-tela.sh — tela 迁产 Thor：产物终验 → 大页热调 → serve 启动 → health 轮询（<build-host> 编排）
# 铁律：密码内联直写 nvidia；setsid 不装 systemd（测试机不固化）
set -u
IP=<BOARD-IP>
D=<build-host>/tela-thor-u-20261207
LOG=$D/thor-board-start.log
log(){ echo "[$(date '+%T')] $*" | tee -a "$LOG"; }

log "==== Thor tela 部署+启动 ===="
# 0) 产物终验（六权重+二进制+compat）
A=$(sshpass -p nvidia ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 nvidia@$IP "for f in <board-data>/tela/tela <board-data>/tela/lib/libcudnn.so.9 <board-data>/tela/scripts/setup_hugepages.sh <board-data>/deploy/cu13/compat135/libcuda.so.1 <board-data>/deploy/cu13/cu135lib/libcudart.so.13 <board-data>/tela/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors <board-data>/tela/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors <board-data>/tela/models/vae/minimax_h3_video_vae_fp16.safetensors <board-data>/tela/models/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors <board-data>/tela/tools/ffprobe; do [ -e \$f ] || echo MISS:\$f; done; echo CHECK-DONE")
if echo "$A" | grep -q MISS; then log "FATAL 产物缺失: $A"; exit 1; fi
log "产物全到位 ✓"

# 1) 大页池 → 22978（12-08 OOM 取证定稿：58G 板 + 媒体栈常驻，26112 会致 TE 冷载 OOM；
#    22978=ComfyUI 同板同负载实证可用值，非池内存留 ~7G 头寸）
log "大页池 → 22978"
sshpass -p nvidia ssh -o StrictHostKeyChecking=no nvidia@$IP "cat /proc/sys/vm/nr_hugepages; sudo -n bash <board-data>/tela/scripts/setup_hugepages.sh 22978" 2>&1 | tee -a "$LOG"

# 2) serve 启动（作者原参数；compat135 必挂——板原生驱动 CU12）
log "tela serve 启动"
sshpass -p nvidia ssh -o StrictHostKeyChecking=no nvidia@$IP "cd <board-data>/tela && PATH=<board-data>/tela/tools:\$PATH H3_CODEC_FFMPEG=<board-data>/tela/tools/ffmpeg-7.0.2 LD_LIBRARY_PATH=<board-data>/tela/lib:<board-data>/deploy/cu13/cu135lib:<board-data>/deploy/cu13/compat135 setsid nohup ./tela serve --models <board-data>/tela/models --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --lora minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors --quant dit=int8 --quant attn=fp8 --quant text=int8 --spark off --cuda-graph on --preload-codecs off --tokenizer <board-data>/tela/tokenizer --listen 0.0.0.0:8765 > <board-data>/tela/serve.log 2>&1 < /dev/null & echo SERVE-PID=\$!" 2>&1 | tee -a "$LOG"

# 3) health 轮询（45G 权重装载，预期 1-3 分钟，上限 8 分钟）
log "health 轮询 8765"
for i in $(seq 1 96); do
  sleep 5
  H=$(curl -s -m 3 http://$IP:8765/health 2>/dev/null)
  if [ -n "$H" ]; then log "READY after $((i*5))s: $H"; exit 0; fi
done
log "FATAL health 超时8min，serve.log 尾部："
sshpass -p nvidia ssh -o StrictHostKeyChecking=no nvidia@$IP "tail -40 <board-data>/tela/serve.log" 2>&1 | tee -a "$LOG"
exit 1
