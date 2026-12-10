#!/bin/bash
# ffmpeg-get.sh — 板上取 ffmpeg+ffprobe（aarch64）
# 先试 johnvansickle 静态版；不行回退列清华 ubuntu-ports deb
cd /tmp || exit 1
rm -f ff.tar.xz
echo "=== 尝试 johnvansickle 静态版（90s 上限）==="
timeout 90 wget -q -O ff.tar.xz https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-arm64-static.tar.xz
SZ=$(stat -c%s ff.tar.xz 2>/dev/null || echo 0)
echo "SIZE=$SZ"
if [ "$SZ" -ge 30000000 ]; then echo "JVS-OK"; exit 0; fi
rm -f ff.tar.xz
echo "=== 回退：清华 ubuntu-ports deb 列表 ==="
wget -qO- "http://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/pool/main/f/ffmpeg/" | grep -oE 'ffmpeg_[0-9][^"]*_arm64\.deb' | sort -u | tail -3
echo "FALLBACK"