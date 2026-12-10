#!/bin/bash
# board-start-tela.sh — 传板完成后的板内部署+启动+健康轮询（<build-host> 上跑，ssh 编排）
# 铁律：密码全程内联直写 nvidia，禁止变量/占位符（12-08 教训）
# 步骤：产物终验 → nvrtc补传 → 大页26112(运行时热调,不动开机配置) → setsid启动(不装systemd=零持久变更) → health轮询
set -u
D=<build-host>/tela-thor-u-20261207
LOG=$D/board-start.log
log(){ echo "[$(date '+%T')] $*" | tee -a "$LOG"; }

log "==== 板内部署+启动 ===="
# 0) 产物终验（传板脚本应已解压 cudnn/脚本 tar）
A=$(sshpass -p nvidia ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 nvidia@<BOARD-IP> "for f in <board-data>/tela/tela <board-data>/tela/lib/libcudnn.so.9 <board-data>/tela/scripts/setup_hugepages.sh <board-data>/tela/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors <board-data>/tela/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors <board-data>/tela/models/vae/minimax_h3_video_vae_fp16.safetensors <board-data>/tela/models/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors; do [ -e \$f ] || echo MISS:\$f; done; echo CHECK-DONE")
if echo "$A" | grep -q MISS; then log "FATAL: 产物缺失: $A"; exit 1; fi
log "产物全到位 ✓"

# 1) nvrtc+builtins 补传（板无 libnvrtc.so.13，二进制 NEEDED 硬需求；109M）
log "nvrtc 补传"
sshpass -p nvidia scp -O -o StrictHostKeyChecking=no $D/nvrtc-stage/libnvrtc.so.13 $D/nvrtc-stage/libnvrtc-builtins.so.13.0.88 nvidia@<BOARD-IP>:<board-data>/tela/lib/ >>"$LOG" 2>&1 || { log "FATAL: nvrtc传板失败"; exit 1; }
sshpass -p nvidia ssh -o StrictHostKeyChecking=no nvidia@<BOARD-IP> "cd <board-data>/tela/lib && ln -sf libnvrtc-builtins.so.13.0.88 libnvrtc-builtins.so.13.0 && ls libnvrtc*" >>"$LOG" 2>&1
log "nvrtc 就绪"

# 2) 大页池 → 26112（51G；运行时热调，重启自动回 23552，不动开机固化配置）
log "大页池 → 26112"
sshpass -p nvidia ssh -o StrictHostKeyChecking=no nvidia@<BOARD-IP> "sudo bash <board-data>/tela/scripts/setup_hugepages.sh 26112" 2>&1 | tee -a "$LOG"

# 3) 启动服务（作者 systemd 单元原参数；setsid 后台，不装 systemd）
#    LD: tela/lib(cudnn9+nvrtc13) + cu135lib(cudart13.5/cublasLt) + compat135(libcuda 前向兼容)
#    12-08 教训：板原生驱动 CUDA12 系，直跑报 "driver version insufficient for runtime 13" → 必须挂 compat135 的 libcuda.so.1
log "tela serve 启动（最终可用版：PATH+tokenizer+compat135）"
sshpass -p nvidia ssh -o StrictHostKeyChecking=no nvidia@<BOARD-IP> "cd <board-data>/tela && PATH=<board-data>/tela/tools:\$PATH H3_CODEC_FFMPEG=<board-data>/tela/tools/ffmpeg-7.0.2 LD_LIBRARY_PATH=<board-data>/tela/lib:<board-data>/deploy/cu13/cu135lib:<board-data>/deploy/cu13/compat135 setsid nohup ./tela serve --models <board-data>/tela/models --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --lora minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors --quant dit=int8 --quant attn=fp8 --quant text=int8 --spark off --cuda-graph on --preload-codecs off --tokenizer <board-data>/tela/tokenizer --listen 0.0.0.0:8765 > <board-data>/tela/serve.log 2>&1 < /dev/null & echo SERVE-PID=\$!" 2>&1 | tee -a "$LOG"

# 4) health 轮询（45G 权重装载+初始化，预期 1-3 分钟；上限 8 分钟）
log "health 轮询（8765）"
for i in $(seq 1 96); do
  sleep 5
  H=$(curl -s -m 3 http://<BOARD-IP>:8765/health 2>/dev/null)
  if [ -n "$H" ]; then log "READY after $((i*5))s: $H"; exit 0; fi
done
log "FATAL: health 超时8min，serve.log 尾部："
sshpass -p nvidia ssh -o StrictHostKeyChecking=no nvidia@<BOARD-IP> "tail -40 <board-data>/tela/serve.log" 2>&1 | tee -a "$LOG"
exit 1