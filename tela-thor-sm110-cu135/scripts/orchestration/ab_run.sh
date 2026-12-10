#!/usr/bin/env bash
# ab_run.sh — tela A/B 验收单任务：提交→轮询→下载成片+16k音频+QC帧→sha256/ffprobe 落盘
# 用法: bash ab_run.sh <板IP> <payload.json> <tag>
# 口径对齐 12-08 Thor 验收（seg01 ASR 逐字 + QC 帧）与 smoke-test.sh（T2V 参数）
set -u
HOST=$1; PAYLOAD=$2; TAG=$3
W=<build-host>/tela-thor-u-20261207
API=http://$HOST:8765
D=$W/ab-cu135; mkdir -p "$D"
LOG=$D/$TAG.log
log(){ echo "[$(date '+%m-%d %T')] $*" | tee -a "$LOG"; }
log "=== $TAG submit → $HOST ==="
H=$(curl -s -m 5 $API/health); log "health: ${H:0:150}"
T0=$(date +%s)
RESP=$(curl -s -m 30 -X POST $API/v1/videos -H "Content-Type: application/json" --data-binary @"$PAYLOAD")
log "submit: ${RESP:0:200}"
VID=$(printf '%s' "$RESP" | python3 -c "import sys,json;d=json.load(sys.stdin);print(d.get('id') or d.get('video_id') or d.get('task_id') or '')" 2>/dev/null)
if [ -z "$VID" ]; then log "FATAL: 任务id解析失败"; exit 1; fi
log "VID=$VID 开始轮询(8s间隔,上限40min)"
for i in $(seq 1 300); do
  sleep 8
  S=$(curl -s -m 10 "$API/v1/videos/$VID")
  ST=$(printf '%s' "$S" | python3 -c "import sys,json;print((json.load(sys.stdin).get('status') or '').lower())" 2>/dev/null)
  EL=$(( $(date +%s) - T0 ))
  if [ $(( i % 8 )) -eq 0 ]; then log "poll ${EL}s status=${ST:-?}"; fi
  case "$ST" in
    completed|done|succeeded|success)
      log "DONE 端到端 ${EL}s"
      curl -s -m 180 -o "$D/$TAG.mp4" "$API/v1/videos/$VID/content"
      SZ=$(stat -c%s "$D/$TAG.mp4" 2>/dev/null || echo 0)
      log "downloaded $SZ bytes"
      ( cd "$D" && sha256sum "$TAG.mp4" >> "$TAG.log" )
      ffmpeg -y -loglevel error -i "$D/$TAG.mp4" -vn -ar 16000 -ac 1 "$D/$TAG-16k.wav"
      ffmpeg -y -loglevel error -ss 1.0 -i "$D/$TAG.mp4" -frames:v 1 "$D/$TAG-qc-f1.jpg"
      ffmpeg -y -loglevel error -ss 3.0 -i "$D/$TAG.mp4" -frames:v 1 "$D/$TAG-qc-mid.jpg"
      ffmpeg -y -loglevel error -ss 5.0 -i "$D/$TAG.mp4" -frames:v 1 "$D/$TAG-qc-late.jpg"
      ffprobe -v error -show_entries format=duration -show_entries stream=codec_type,codec_name,width,height,nb_frames -of compact "$D/$TAG.mp4" 2>&1 | tee -a "$LOG"
      log "产物齐: $D/$TAG.mp4 / -16k.wav / -qc-*.jpg / sha256入log"
      exit 0;;
    failed|error)
      log "FAILED: ${S:0:400}"; exit 1;;
  esac
done
log "TIMEOUT 40min"
exit 1
