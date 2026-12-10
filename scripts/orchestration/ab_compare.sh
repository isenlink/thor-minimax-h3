#!/bin/bash
# ab_compare.sh — 旧(13.1 build) vs 新(13.5 nvcc build) 二进制 A/B 验收对比
# 口径：sha256/尺寸/规格 + 逐帧 PSNR + T1 台词 ASR 逐字（FunASR paraformer-zh，12-08 验收同款）
# 对比组：t1-old↔t1-new / t2-old↔t2-new / t2-new↔t2-new2(同二进制复现性)
set -u
W=<build-host>/tela-thor-u-20261207
D=$W/ab-cu135
PY=/opt/video-ai-env/bin/python3
LOG=$D/compare.log
log(){ echo "[$(date '+%T')] $*" | tee -a "$LOG"; }

log "==== A/B 对比开始 ===="
for pair in "t1-old t1-new" "t2-old t2-new" "t2-new t2-new2"; do
  # shellcheck disable=SC2086
  set -- $pair; OLD=$1; NEW=$2
  log "---- $OLD vs $NEW ----"
  for t in "$OLD" "$NEW"; do
    if [ -e "$D/$t.mp4" ]; then
      log "$t: $(stat -c%s "$D/$t.mp4") bytes  sha256=$(sha256sum "$D/$t.mp4" | cut -c1-16)…"
      ffprobe -v error -show_entries format=duration -show_entries stream=codec_type,codec_name,width,height,nb_frames -of compact "$D/$t.mp4" 2>&1 | tee -a "$LOG"
    else
      log "MISSING: $D/$t.mp4"
    fi
  done
  if [ -e "$D/$OLD.mp4" ] && [ -e "$D/$NEW.mp4" ]; then
    ffmpeg -i "$D/$NEW.mp4" -i "$D/$OLD.mp4" -filter_complex "[0:v][1:v]psnr" -f null - 2>&1 | grep -iE "PSNR" | tee -a "$LOG"
  fi
done

log "---- T1 台词 ASR 逐字核对 ----"
log "期望台词: 大家好，我是<person>净水小雅 / 今天聊一个女生都关心的话题"
for t in t1-old t1-new; do
  [ -e "$D/$t-16k.wav" ] || { log "MISSING wav: $t"; continue; }
  CODE="from funasr import AutoModel; m=AutoModel(model='paraformer-zh'); print('ASRTXT:'+(m.generate(input='$D/$t-16k.wav')[0]['text']))"
  timeout 300 $PY -c "$CODE" 2>/dev/null | grep "ASRTXT" | tee -a "$LOG" || log "$t ASR 失败"
done
log "==== 对比完成（QC 帧人工/视觉复核另跑）===="
