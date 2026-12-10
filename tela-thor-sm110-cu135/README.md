# tela × MiniMax-H3 · NVIDIA DRIVE Thor（sm_110）移植线 — 预编译二进制 + 全套资料

> **上游项目**：[sfumato-ai/tela](https://github.com/sfumato-ai/tela) v0.5.1（MiniMax-H3 音视频+生图裸金属 C++20/CUDA 引擎）。**原作请移步上游**；本仓是其在 **NVIDIA DRIVE Thor（aarch64 / sm_110 / CUDA 13.5.37）** 上的移植与深度优化线，含预编译二进制、交叉编译配方、部署脚本与验收记录。
>
> 许可：tela 上游 = Sfumato Source-Available Community License v1.0（见 `docs/tela-upstream-LICENSE.txt`）；Thor 移植 overlay = MIT（见 `docs/thor-u-port/LICENSE`，© 2026 promisezackr）；权重 = 各自原许可（HF 页面为准）。**再分发条件 = 保留 LICENSE + 注明修改 + 下游同约束**（修改全量 diff 见 `docs/thor-port-modifications.patch`）。

---

## 一句话

`sfumato-ai/tela` v0.5.1 移植到 Thor（sm_110）的**已验收**路线——CUDA 13.5.37（GA）工具链预编译二进制 + 交叉编译配方 + 部署脚本 + 运行库坐标 + 权重坐标，一包齐。核心优化：**纯 INT8 权重 + 全量 BF16 `tcgen05` 张量核心（Linear + Attention 双通）**，单板端到端 5.17s 音视频生成压进 **52.16s**（比原版 tela 快 3.01×）。详见 [`docs/thor-u-port/README.md`](docs/thor-u-port/README.md)（中英双版）。

## 验收结论（2026-12-09 同板 A/B：旧 CUDA 13.1 件 vs 新 CUDA 13.5 件）

- **T2V** 768×448 / 124 帧：新旧 **sha256 逐位一致**，PSNR=inf，复现性二次验证逐位一致
- **T1 I2V** 704×1280 / 141 帧：PSNR avg **36.79 dB**（门槛 32.8）+ FunASR 台词逐字命中 + 视觉 QC 过
- 速度持平（噪声级）
- 全过程记录：`docs/BUILD-ACCEPTANCE-NOTES.md`

## 目录导览

```
binary/            预编译二进制（tela，ELF aarch64 PIE · sm_110）+ MANIFEST.sha256
                   —— 40.8MB 走 Releases 下载（见下方「二进制下载」），不进 git 树
docs/              BUILD-ACCEPTANCE-NOTES.md（构建/部署/验收全记录）
                   usage-api.md（服务调用口径，已脱敏）
                   cross-toolchain-cu135.cmake（交叉工具链）
                   thor-port-modifications.patch（修改全量 diff，13 文件/731 行）
                   thor-u-port/（移植仓：README 中英 + MIT LICENSE + src_overlay + scripts/systemd）
                   build-logs/（成功件 + 两次失败记录，坑位全在 NOTES）
                   tela-upstream-LICENSE.txt / THIRD_PARTY_NOTICES.txt
scripts/board/     板端：serve 包装、systemd 单元、自愈合 restore_overlay.sh
scripts/orchestration/  编排侧：传板/部署/冒烟/AB 验收/上游抓取
tokenizer/         4 件 11M（tokenizer.json 等），放 $TELA_ROOT/tokenizer/
weights-info/      WEIGHTS-MANIFEST.md：8 件权重精确字节 + HF 坐标（逐件核验 ✓）
SHA256SUMS.txt     总校验表（核验：cd 包根 && sha256sum -c SHA256SUMS.txt）
```

## 二进制下载

预编译二进制 `binary/tela`（40,862,112 B，ELF aarch64 PIE · sm_110 · `-cudart=shared`）随本分支 **Releases** 分发：

| 文件 | 大小 | sha256 |
|---|---|---|
| `tela` | 40,862,112 B | `1e0712f78159e9c159b2fa500a1167cbbc455e92227c89a1c5ef621e8060e633` |

下载后校验：

```bash
sha256sum -c SHA256SUMS.txt
```

## 硬件 / 软件前置（板端）

- **Thor-U 级**：NVIDIA DRIVE Thor · aarch64 · **sm_110** · 58–64G 统一内存（32G 板跑不下视频线）
- 大页 `vm.nr_hugepages=25600`（50G）sysctl 开机固化 + 干净重启；数据分区空闲 ≥80G
- 驱动 CUDA 13.x 系（R620 分支）；驱动过旧 → `LD_LIBRARY_PATH` 挂 compat 垫片
- 自行构建时：CUDA 13.0+ / cuDNN 9.20+（sm_110 tcgen05 SDPA）/ CMake 3.31+ / Ninja / g++ 13+

## 运行依赖去哪拿

| 依赖 | 来源 |
|---|---|
| libcudnn.so.9 全家 | PyPI `nvidia-cudnn-cu13` aarch64 wheel（或 NVIDIA 官方源），解到 `$TELA_ROOT/lib/` |
| libnvrtc.so.13 + builtins | PyPI `nvidia-cuda-nvrtc` wheel；放好后 `ln -sf libnvrtc-builtins.so.13.0.88 libnvrtc-builtins.so.13.0` |
| libcudart.so.13 + libcublasLt.so.13 + compat 垫片 | CUDA 13.5.37 官方 runtime wheel + `cuda-compat-orin` deb |
| ffmpeg / ffprobe | 自行编译或静态构建包（本分支不带，避免体积） |
| 权重（8 件 66.7G） | **HF 自拉**（本分支不含）：`weights-info/WEIGHTS-MANIFEST.md`，坐标逐件核验过字节 |
| tela 源码 | 上游公开：`github.com/sfumato-ai/tela` tag `v0.5.1` |

## 快速开始

```bash
# 1. 放置权重（按 WEIGHTS-MANIFEST.md 的 HF 坐标自拉）
# 2. 配置大页池
sudo sysctl -w vm.nr_hugepages=25600
# 3. 启动服务（见 docs/usage-api.md 与 scripts/board/serve-tela-thor.sh）
./tela serve --models "$TELA_ROOT/models" --checkpoint ... --listen 0.0.0.0:8765
# 4. 健康检查
curl http://127.0.0.1:8765/health
```

完整调用口径（生图 / 视频 / 显存管理 / 常见报错）见 [`docs/usage-api.md`](docs/usage-api.md)。

## 许可与署名

- 上游 [sfumato-ai/tela](https://github.com/sfumato-ai/tela) v0.5.1 — Sfumato Source-Available Community License v1.0
- Thor 移植 overlay — MIT（© 2026 promisezackr），见 `docs/thor-u-port/LICENSE`
- 第三方组件通知 — `docs/THIRD_PARTY_NOTICES.txt`（CUTLASS BSD-3 等）
- 权重 — 各自原许可（MiniMax H3 Community License Agreement 等，HF 页面为准）