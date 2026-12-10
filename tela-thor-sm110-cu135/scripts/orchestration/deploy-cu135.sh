#!/bin/bash
# deploy-cu135-thor.sh — 13.5 nvcc 重编 tela 二进制部署 Thor + 重启 + health（失败自动回滚）
# 铁律：密码内联直写 nvidia（12-08 教训）；板上仅单文件替换 tela（12-08 部署即无 .so，w4a4 库不上板）
# 前提：build-aarch64-cu135/tela 已构建完成；大页池维持现状 25600（与基线 T1-old/T2-old 同池，勿动）
set -u
IP=<BOARD-IP>
W=<build-host>/tela-thor-u-20261207
V=$W/versions/v0.5.1-cu135-thor
LOG=$W/deploy-cu135.log
SSH_OPTS="-o StrictHostKeyChecking=no -o ConnectTimeout=15"
log(){ echo "[$(date '+%T')] $*" | tee -a "$LOG"; }

log "==== 13.5 二进制部署 → Thor ===="
# 0) 本地终验：架构 + sha256 + NEEDED soname
BIN=$W/build-aarch64-cu135/tela
[ -e "$BIN" ] || { log "FATAL: $BIN 不存在，构建未完成"; exit 1; }
file "$BIN" | tee -a "$LOG"
file "$BIN" | grep -q "ARM aarch64" || { log "FATAL: 非 aarch64，终止"; exit 1; }
sha256sum "$BIN" | tee -a "$LOG"
readelf -d "$BIN" | grep NEEDED | tee -a "$LOG"

# 1) 归档 versions/（定稿参数当场落盘纪律）
mkdir -p "$V"
cp -a "$BIN" "$V/tela"
cp -a "$W/configure-cu135.log" "$W/build-cu135.log" "$W/cross-toolchain-cu135.cmake" "$V/" 2>/dev/null
( cd "$V" && sha256sum tela > MANIFEST.sha256 )
log "已归档 $V/MANIFEST.sha256"

# 2) 记旧进程号（重启后比对证明换新）
OLD_PID=$(sshpass -p nvidia ssh $SSH_OPTS nvidia@$IP "pgrep -f './tela serve' | head -1")
log "重启前进程 PID=$OLD_PID"

# 3) 传板（scp -O + 远端 sha256 核验，3 次重试；板无 rsync）
for att in 1 2 3; do
  sshpass -p nvidia scp -O $SSH_OPTS "$BIN" nvidia@$IP:<board-data>/tela/tela.new-135 >>"$LOG" 2>&1 && break
  log "传板尝试 $att 失败"; sleep 5
  [ "$att" = 3 ] && { log "FATAL: 传板失败"; exit 1; }
done
RS=$(sshpass -p nvidia ssh $SSH_OPTS nvidia@$IP "sha256sum <board-data>/tela/tela.new-135 | cut -d' ' -f1")
LS=$(sha256sum "$BIN" | cut -d' ' -f1)
[ "$RS" = "$LS" ] || { log "FATAL: 板端sha256不符 本地=$LS 远端=$RS"; exit 1; }
log "传板 sha256 一致 ✓ ($LS)"

# 4) 备份旧件 + 原子替换（目录 nvidia 属主，文件操作无需 sudo）
sshpass -p nvidia ssh $SSH_OPTS nvidia@$IP "cd <board-data>/tela && cp -a tela tela.bak-b48d415b-13.1 && mv tela.new-135 tela && chmod +x tela && sha256sum tela | cut -c1-16 && ls -la tela tela.bak-b48d415b-13.1" 2>&1 | tee -a "$LOG"

# 5) 重启服务（thor-tela-h3.service → serve-tela-thor.sh → exec ./tela；大页池不动）
log "systemctl restart thor-tela-h3"
sshpass -p nvidia ssh $SSH_OPTS nvidia@$IP "sudo -n systemctl restart thor-tela-h3 && echo RESTART-CMD-OK" 2>&1 | tee -a "$LOG"

# 6) health 轮询（冷载预期 1-3 分钟，上限 8 分钟）
for i in $(seq 1 96); do
  sleep 5
  H=$(curl -s -m 3 http://$IP:8765/health 2>/dev/null)
  if [ -n "$H" ]; then
    log "READY after $((i*5))s: ${H:0:160}"
    sshpass -p nvidia ssh $SSH_OPTS nvidia@$IP "NP=\$(pgrep -f './tela serve' | head -1); echo NEW_PID=\$NP; [ \"\$NP\" != \"$OLD_PID\" ] && echo PID-CHANGED-OK || echo PID-SAME-WARN; readlink /proc/\$NP/exe; tail -3 <board-data>/tela/serve.log" 2>&1 | tee -a "$LOG"
    log "==== 部署成功：13.5 二进制已上岗 ===="
    exit 0
  fi
done

# 7) 超时回滚
log "health 超时 8min —— 执行回滚"
sshpass -p nvidia ssh $SSH_OPTS nvidia@$IP "cd <board-data>/tela && mv -f tela.bak-b48d415b-13.1 tela && sudo -n systemctl restart thor-tela-h3; sleep 20; tail -20 serve.log" 2>&1 | tee -a "$LOG"
exit 1
