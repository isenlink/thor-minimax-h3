#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
#  restore_overlay.sh — Thor 服务自愈恢复（v2.1, 2026-12-08）
#
#  本板:       Thor  (SN=<BOARD-SN>  IP=<BOARD-IP>)
#  现役服务:   tela v0.5.1 (MiniMax-H3 视频+音频生成引擎) @8765
#              —— 2026-12-08 部署, 替代旧 sd.cpp(8092) H3 线与 qwen3.6-35b(8081) 线。
#
#  用途: 脏断电/复机后, 重装 tela 自启 unit(overlay 吞 /etc 后) + 拉起 8765。
#        复机主流程仍走 thor_bare_metal_recover.py(串口), 本脚本在其后跑,
#        或人工 SSH/串口直接跑。
#  原则: 每步 fail-open 幂等, 任何一步失败不停脚本; 母本全在 <board-data> 持久层
#
#  版本历史:
#    v2.1 2026-12-08  ★大页缺口修复(明天断电前): tela 的 vram_total=大页池×2MiB,
#                     断电后 sysctl.d 99-zz-hugepages.conf 随 overlay 丢、出厂
#                     sysctl.conf=10240(20G) 装不下 tela 权重(21G DiT+25G text_encoder)
#                     → ②段从"只读报告"改为【主动设 25600+补写 sysctl.d】, 并提前到
#                     tela 收编之前(否则 tela 先 start 时大页还是 20G 必挂)。
#    v2.0 2026-12-08  ★服务线换代: 现役 = tela v0.5.1 @8765(视频+音频生成)。
#                     旧 H3(sd.cpp @8092) 与 qwen3.6-35b(llm_server @8081) 两线退役。
#                     ①段改为 tela 收编; 删除 H3/35b 互斥开关、glm-local-thor 检查、
#                     ②-e H3(8092) 拉起、H3-AUTO-START-OK 闸门。
#                     ②-b swap 按 4G 重建(<requester>令); ②-d httpshare 迁 tela/uploads。
#    v1.5 2026-10-21  ②-e H3 同步拉起(已随服务线换代删除)
#    v1.4 2026-10-21  ⓪ 自举段(自愈 unit 重装 + enable)
#    v1.3 2026-10-20  ②-c 网络清理段(死路由/死IP/车端DNS)
#    v1.2 2026-10-18  ①段 H3/35b 开关(已随服务线换代删除)
#    v1.1 2026-10-18  大页 46G→50G(25600) + 8G swap
#    v1.0 2026-10-17  持久 unit + 母本进持久层 + 本脚本重装
# ═══════════════════════════════════════════════════════════════════════
set +e
LOG=<board-data>/restore_last.log
exec > "$LOG" 2>&1
echo "===== thor restore v2.1 start $(date) ====="

########## ⓪ 自举: 重装自身开机自启 unit (v1.4, 幂等) ##########
# 本脚本历史上无任何开机触发点, 唯一调用路径=人工/复机流程。
# 自举机制: 只要本脚本被跑一次, 就把自启 unit 重装回 /etc + enable,
# 之后每次开机(含脏断电复机)由 systemd 自动调本脚本 → 自愈链永久在线。
# unit 母本在本持久层; /etc 被 overlay 吞后, 复机流程人工跑一次本脚本即自动装回。
SELFHEAL_SRC=<board-data>/restore_overlay_selfheal.service
SELFHEAL_DST=/etc/systemd/system/thor-restore-selfheal.service
if [ -f "$SELFHEAL_SRC" ]; then
  if ! cmp -s "$SELFHEAL_SRC" "$SELFHEAL_DST" 2>/dev/null; then
    cp -f "$SELFHEAL_SRC" "$SELFHEAL_DST" 2>/dev/null
    chown root:root "$SELFHEAL_DST" 2>/dev/null
    chmod 644 "$SELFHEAL_DST" 2>/dev/null
    systemctl daemon-reload 2>/dev/null
    echo "[0] selfheal unit 已重装到 /etc"
  fi
  systemctl is-enabled thor-restore-selfheal.service >/dev/null 2>&1 || \
    systemctl enable thor-restore-selfheal.service 2>/dev/null
  echo "[0] selfheal: installed=$(test -f "$SELFHEAL_DST" && echo yes || echo NO) enabled=$(systemctl is-enabled thor-restore-selfheal.service 2>/dev/null)"
else
  echo "[0] selfheal unit 母本缺失: $SELFHEAL_SRC (本次能跑, 下次开机仍不会自启!)"
fi

########## ① 大页池设置 (25600=50G, v2.1, 必须在 tela 收编之前) ##########
# tela 的 vram_total = 大页池 × 2MiB(实测 45956MiB=22978 页)。断电后
# /etc/sysctl.d/99-zz-hugepages.conf 随 overlay 丢、出厂 sysctl.conf=10240(20G)
# 装不下 tela 权重(21G DiT + 25G text_encoder), 故必须补写 sysctl.d + live 设 25600。
# drop_caches+compact_memory 兜底: 连续物理页不足时先回收再压紧。
echo "vm.nr_hugepages = 25600" > /etc/sysctl.d/99-zz-hugepages.conf 2>/dev/null
_n=0
while [ "$(cat /proc/sys/vm/nr_hugepages 2>/dev/null)" != "25600" ] && [ $_n -lt 3 ]; do
  echo 25600 > /proc/sys/vm/nr_hugepages 2>/dev/null
  sleep 2
  if [ "$(cat /proc/sys/vm/nr_hugepages 2>/dev/null)" != "25600" ]; then
    sync; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null
    echo 1 > /proc/sys/vm/compact_memory 2>/dev/null
    echo 25600 > /proc/sys/vm/nr_hugepages 2>/dev/null
  fi
  _n=$((_n+1))
done
echo "[1] hugepages=$(cat /proc/sys/vm/nr_hugepages 2>/dev/null) (目标 25600=50G)"

########## ② tela 服务自启: 重装 unit + 拉起 (v2.0) ##########
# 现役 = tela v0.5.1 @8765。部署=<board-data>/tela (tela 二进制 + models/ + lib/ +
# tools/ + tokenizer/), unit 母本 thor-tela-h3.service 与包装脚本
# serve-tela-thor.sh 同放该目录(持久层)。unit ExecStart=serve-tela-thor.sh,
# 内含必需环境变量(PATH/H3_CODEC_FFMPEG/LD_LIBRARY_PATH), 值从实际运行进程
# /proc/<pid>/cmdline + 父进程环境实测取得, 勿手改。
TELA_ROOT=<board-data>/tela
TELA_UNIT=thor-tela-h3.service
if [ -f "$TELA_ROOT/$TELA_UNIT" ] && [ -x "$TELA_ROOT/serve-tela-thor.sh" ] && [ -x "$TELA_ROOT/tela" ]; then
  cp -f "$TELA_ROOT/$TELA_UNIT" /etc/systemd/system/"$TELA_UNIT" 2>/dev/null
  chmod 644 /etc/systemd/system/"$TELA_UNIT" 2>/dev/null
  systemctl daemon-reload 2>/dev/null
  systemctl enable "$TELA_UNIT" 2>/dev/null
  systemctl start "$TELA_UNIT" 2>/dev/null
else
  echo "[2] WARN: tela 母本缺失 ($TELA_ROOT/{$TELA_UNIT,serve-tela-thor.sh,tela}), 跳过拉起"
fi
echo "[2] tela=$(systemctl is-active $TELA_UNIT 2>/dev/null)"

########## ③ swap 重建/校验 (4G, <requester>令 12-08) ##########
# fstab 幂等补写(overlay 脏断电会丢); swapfile 缺失/尺寸不对 → 重建; 再 swapon 激活。
SWAPF=<board-data>/swap/swapfile
SWAP_SIZE_MB=4096
grep -q "$SWAPF" /etc/fstab 2>/dev/null || echo "$SWAPF none swap sw,nofail 0 0" >> /etc/fstab
_need=no
if [ ! -f "$SWAPF" ]; then
  _need=yes
else
  _sz=$(stat -c %s "$SWAPF" 2>/dev/null || echo 0)
  [ "$_sz" -lt $(( (SWAP_SIZE_MB-256) * 1024 * 1024 )) ] && _need=yes
fi
if [ "$_need" = "yes" ]; then
  swapoff "$SWAPF" 2>/dev/null || true
  rm -f "$SWAPF"
  dd if=/dev/zero of="$SWAPF" bs=1M count=$SWAP_SIZE_MB status=none 2>/dev/null
  chmod 600 "$SWAPF"
  mkswap "$SWAPF" 2>/dev/null
  echo "[3] swapfile 重建 ${SWAP_SIZE_MB}M"
fi
swapon -a 2>/dev/null || true
swapon "$SWAPF" 2>/dev/null || true
echo "[3] swap_total=$(grep SwapTotal /proc/meminfo 2>/dev/null | awk '{print $2}')kB swapfile=$(test -f "$SWAPF" && stat -c %s "$SWAPF" 2>/dev/null || echo MISSING)"

########## ④ 网络清理: 车端死路由/死IP/车端DNS (v1.3, 照模板口径, 幂等) ##########
# 厂商服务/MCU 开机给 mgbe 注入 default via 198.18.43.17(不可达外网) → 与 enx 的
# <LAN-GW> 形成 ECMP 双默认路由, 出网流量交替走死网关 → 间歇/全断。
# 每次干净开机都会重新注入, 故本段必须每轮跑(幂等, 无死路由时静默通过)。
ip route show default 2>/dev/null | awk '$3 ~ /^198\.18\.43\./ || $3 ~ /^10\.201\./ {print $3, $5}' | \
  while read -r gw dev; do
    ip route del default via "$gw" dev "$dev" 2>/dev/null && echo "[4] 已删死路由 via $gw dev $dev"
  done
ip -4 addr show 2>/dev/null | awk '/inet 10\.0\.0\.2\// {print $NF}' | while read -r dev; do
  ip addr del 10.0.0.2/24 dev "$dev" 2>/dev/null && echo "[4] 已删死IP 10.0.0.2 dev $dev"
done
if grep -qE "nameserver (10\.201\.|198\.18\.)" /etc/resolv.conf 2>/dev/null; then
  printf "nameserver <LAN-GW>\nnameserver 223.5.5.5\n" > /etc/resolv.conf 2>/dev/null
  ln -sf /run/systemd/resolve/stub-resolv.conf /etc/resolv.conf 2>/dev/null
  echo "[4] DNS 已改回实验室(原车端 DNS)"
fi
echo "[4] 默认路由(清理后): $(ip route show default 2>/dev/null | tr '\n' ' | ')"

########## ⑤ tela 产物只读 HTTP 共享 (v2.0, 幂等) ##########
# 12-08 服务线换代: 共享源从旧 sd.cpp 产物 sdcpp-verify/out 迁到 tela 工作目录
# <board-data>/tela/uploads (tela 产物经 API 返回不落盘, uploads 是唯一文件工作目录)。
bash <board-data>/httpshare.sh >>"$LOG" 2>&1
echo "[5] httpshare: $(ss -tln 2>/dev/null | grep -c ':8000 ') 个监听 → http://<BOARD-IP>:8000/"

########## ⑥ 端口验收 ##########
echo "[6] tela8765=$(ss -tln 2>/dev/null | grep -c ':8765 ') (预期 1)"
echo "===== thor restore v2.1 end $(date) ====="
