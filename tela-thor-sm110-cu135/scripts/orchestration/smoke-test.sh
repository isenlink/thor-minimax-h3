#!/bin/bash
# smoke-test.sh — tela 冒烟+测速（<build-host> 上跑，API → Thor:8765）
# 用法: bash smoke-test.sh [seed] [tag]   默认 seed=42 tag=run1
# API 语义（源码 engine_serve.cpp 证实）: POST /v1/videos → 202+任务id；GET /v1/videos/{id} → 进度
set -u
SEED=${1:-42}
TAG=${2:-run1}
API=http://<BOARD-IP>:8765
B=<build-host>/tela-thor-u-20261207/smoke-out
mkdir -p "$B"
LOG=$B/smoke-$TAG.log
log(){ echo "[$(date '+%T')] $*" | tee -a "$LOG"; }

PROMPT="A sleek silver sports car cruising through neon-lit streets at night in light rain, wet asphalt reflections, engine purr, cinematic 24fps"

log "=== 冒烟 seed=$SEED tag=$TAG ==="
log "health: $(curl -s -m 5 $API/health || echo CURL-FAIL)"

T0=$(date +%s.%N)
RESP=$(curl -s -m 15 -X POST $API/v1/videos -H "Content-Type: application/json" \
  -d "{\"prompt\": \"$PROMPT\", \"size\": \"768x448\", \"frames\": 124, \"steps\": 8, \"seed\": $SEED}")
log "submit响应: $RESP"
echo "$RESP" > "$B/submit-$TAG.json"

VID=$(echo "$RESP" | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    for k in ('id', 'video_id', 'task_id', 'vid'):
        if k in d:
            print(d[k]); break
except Exception as e:
    print('PARSE-FAIL', e, file=sys.stderr)")
log "VID=$VID"
[ -z "$VID" ] && { log "FATAL: 任务id解析失败"; exit 1; }

# 轮询：作者口径 52.16s 端到端；首跑可能含预热，上限 20min
for i in $(seq 1 240); do
  sleep 5
  S=$(curl -s -m 10 "$API/v1/videos/$VID")
  T1=$(date +%s.%N)
  EL=$(echo "$T1 $T0" | awk '{printf "%.1f", $1-$2}')
  ST=$(echo "$S" | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    print(d.get('status') or d.get('state') or '')
except Exception:
    print('')")
  case "$ST" in
    completed|succeeded|done|finished)
      log "DONE ${EL}s status=$ST"
      echo "$S" > "$B/result-$TAG.json"
      echo "$S" | python3 -c "
import sys, json
d = json.load(sys.stdin)
def walk(o, p=''):
    if isinstance(o, dict):
        for k, v in o.items(): walk(v, p + '/' + k)
    elif isinstance(o, list):
        for j, v in enumerate(o): walk(v, p + '[%d]' % j)
    elif isinstance(o, str) and ('.mp4' in o or '.webm' in o or o.startswith('/')):
        print('OUTFILE', p, o)
walk(d)" | tee -a "$LOG"
      exit 0 ;;
    failed|error|cancelled)
      log "FAILED ${EL}s: $S"; exit 1 ;;
  esac
  [ $((i % 12)) = 0 ] && log "...运行中 ${EL}s status=$ST raw=$(echo "$S" | head -c 300)"
done
log "FATAL: 20min超时"
exit 1