#!/bin/bash
# Thor 传板 v2（2026-12-08 00:20）：scp -O 逐件 + 尺寸核验 + 3次重试（板无 rsync）
# 铁律：密码全程内联直写 nvidia，禁止变量/占位符（12-08 教训：占位符泄漏致全拒）
set -u
SSH_OPTS="-o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o ServerAliveCountMax=10 -o ConnectTimeout=15"
B=<build-host>/tela-thor-u-20261207
R=nvidia@<BOARD-IP>
BASE=<board-data>/tela
LOG=$B/transfer.log

log(){ echo "[$(date '+%T')] $*" >> "$LOG"; }

log "==== 传板开始 v2 ===="
REMOTE_INFO=$(sshpass -p nvidia ssh $SSH_OPTS $R "command -v scp >/dev/null && echo SCP-OK || echo SCP-MISSING; df -h <board-data> | tail -1") || { log "FATAL: 板子SSH不通"; exit 1; }
log "板探测: $REMOTE_INFO"
case "$REMOTE_INFO" in *SCP-OK*) HAVE_SCP=1;; *) HAVE_SCP=0;; esac

sshpass -p nvidia ssh $SSH_OPTS $R "sudo mkdir -p $BASE/models/diffusion_models $BASE/models/text_encoders $BASE/models/vae $BASE/models/loras $BASE/lib $BASE/scripts && sudo chown -R nvidia:nvidia $BASE" || { log "FATAL: 建目录失败"; exit 1; }

# 目录类先打 tar（cudnn 库 918M + 移植脚本）
[ -f "$B/cudnn-lib.tar" ] || tar cf "$B/cudnn-lib.tar" -C /opt/venv/lib/python3.12/site-packages/nvidia/cudnn lib
[ -f "$B/port-scripts.tar" ] || tar cf "$B/port-scripts.tar" -C "$B/thor-u-port" scripts systemd
log "tar打包完成: cudnn-lib.tar=$(stat -c%s "$B/cudnn-lib.tar") port-scripts.tar=$(stat -c%s "$B/port-scripts.tar")"

push(){ # $1=本地文件 $2=板上目标目录 $3=标签
  local src="$1" dst="$2" label="$3" sz szr att ok
  sz=$(stat -c%s "$src" 2>/dev/null) || { log "[FAIL] $label 本地尺寸读不到"; return 1; }
  szr=$(sshpass -p nvidia ssh $SSH_OPTS $R "stat -c%s '$dst/$(basename "$src")' 2>/dev/null || echo 0")
  if [ "$szr" = "$sz" ]; then log "[SKIP] $label 已完整($sz)"; return 0; fi
  for att in 1 2 3; do
    log "[XFER$att] $label size=$sz 开始"
    ok=0
    if [ "$HAVE_SCP" = "1" ]; then
      sshpass -p nvidia scp -O $SSH_OPTS "$src" "$R:$dst/" >>"$LOG" 2>&1 && ok=1
    else
      sshpass -p nvidia ssh $SSH_OPTS $R "cat > '$dst/$(basename "$src")'" < "$src" >>"$LOG" 2>&1 && ok=1
    fi
    if [ "$ok" = "1" ]; then
      szr=$(sshpass -p nvidia ssh $SSH_OPTS $R "stat -c%s '$dst/$(basename "$src")' 2>/dev/null || echo 0")
      if [ "$szr" = "$sz" ]; then log "[OK] $label 核验=$szr"; return 0; fi
      log "[SIZE-MISMATCH] $label 板上=$szr 期望=$sz"
    else
      log "[FAIL] $label 第$att次传输失败"
    fi
    sleep 5
  done
  log "[GIVEUP] $label 3次全失败"
  return 1
}

push "$B/build-aarch64/tela" $BASE "二进制tela 41M"
push "$B/cudnn-lib.tar" $BASE/lib "cuDNN库tar 918M"
push "$B/port-scripts.tar" $BASE/scripts "移植脚本tar"
push "$B/weights-extra/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors" $BASE/models/loras "8stepLoRA 1.9G"
push "$B/weights-extra/vae/minimax_h3_video_vae_int8_convrot.safetensors" $BASE/models/vae "video_vae_int8 2.6G"
push <model-lib>/MiniMax-H3/vae/minimax_h3_audio_vae_fp32.safetensors $BASE/models/vae "audio_vae 578M"
push <model-lib>/MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors $BASE/models/vae "video_vae_fp16 4.9G"
push <model-lib>/MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors $BASE/models/diffusion_models "FL2VA 19.5G"
push <model-lib>/MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors $BASE/models/text_encoders "qwen3vl 25.3G"

log "==== 板端解压与终验 ===="
sshpass -p nvidia ssh $SSH_OPTS $R "cd $BASE/lib && tar xf cudnn-lib.tar --strip-components=1 && cd $BASE/scripts && tar xf port-scripts.tar && rm -f $BASE/lib/cudnn-lib.tar $BASE/scripts/port-scripts.tar; echo ---LS---; ls $BASE/; echo ---MODELS---; ls -la $BASE/models/*/ | grep -vE '^total|^d'; echo ---DU---; du -sh $BASE; echo ---DF---; df -h <board-data> | tail -1; echo ---SHA---; sha256sum $BASE/tela" >>"$LOG" 2>&1
log "==== 传板结束 ===="