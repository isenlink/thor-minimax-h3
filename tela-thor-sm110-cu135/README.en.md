# tela × MiniMax-H3 · NVIDIA DRIVE Thor (sm_110) Port Line — Prebuilt Binary + Full Kit

> **Upstream**: [sfumato-ai/tela](https://github.com/sfumato-ai/tela) v0.5.1 (MiniMax-H3 audio+video+image bare-metal C++20/CUDA engine). **Go to upstream for the original**; this branch is its port and deep-optimization line on **NVIDIA DRIVE Thor (aarch64 / sm_110 / CUDA 13.5.37)**, with a prebuilt binary, cross-compile recipe, deploy scripts, and acceptance records.
>
> Licenses: tela upstream = Sfumato Source-Available Community License v1.0 (see `docs/tela-upstream-LICENSE.txt`); Thor port overlay = MIT (see `docs/thor-u-port/LICENSE`, © 2026 promisezackr); weights = their original licenses (see HF pages). **Redistribution condition = keep LICENSE + note modifications + same constraint downstream** (full modification diff: `docs/thor-port-modifications.patch`).

---

## One-liner

Port of `sfumato-ai/tela` v0.5.1 to Thor (sm_110), **accepted** — CUDA 13.5.37 (GA) toolchain prebuilt binary + cross-compile recipe + deploy scripts + runtime-lib coordinates + weight coordinates, all in one kit. Core optimization: **pure-INT8 weights + full-BF16 `tcgen05` tensor cores (Linear + Attention both paths)**, single-board end-to-end 5.17s audio-video generation squeezed into **52.16s** (3.01× faster than vanilla tela). See [`docs/thor-u-port/README_EN.md`](docs/thor-u-port/README_EN.md) for details.

## Acceptance (2026-12-09 same-board A/B: old CUDA 13.1 vs new CUDA 13.5)

- **T2V** 768×448 / 124 frames: old vs new **sha256 bit-identical**, PSNR=inf, reproducibility re-verified bit-identical
- **T1 I2V** 704×1280 / 141 frames: PSNR avg **36.79 dB** (threshold 32.8) + FunASR dialogue verbatim match + visual QC pass
- Speed parity (noise-level)
- Full record: `docs/BUILD-ACCEPTANCE-NOTES.md`

## Directory guide

```
binary/            Prebuilt binary (tela, ELF aarch64 PIE · sm_110) + MANIFEST.sha256
                   —— 40.8MB distributed via Releases (see "Binary download"), not in git tree
docs/              BUILD-ACCEPTANCE-NOTES.md (build/deploy/acceptance full record)
                   usage-api.md (service API, sanitized)
                   cross-toolchain-cu135.cmake (cross toolchain)
                   thor-port-modifications.patch (full modification diff, 13 files/731 lines)
                   thor-u-port/ (port repo: bilingual README + MIT LICENSE + src_overlay + scripts/systemd)
                   build-logs/ (success + two failure records, pitfalls all in NOTES)
                   tela-upstream-LICENSE.txt / THIRD_PARTY_NOTICES.txt
scripts/board/     Board side: serve wrapper, systemd units, self-healing restore_overlay.sh
scripts/orchestration/  Orchestration side: transfer/deploy/smoke/AB-acceptance/upstream fetch
tokenizer/         4 files 11M (tokenizer.json etc.), put under $TELA_ROOT/tokenizer/
weights-info/      WEIGHTS-MANIFEST.md: 8 weights exact bytes + HF coordinates (verified ✓)
SHA256SUMS.txt     Master checksum table (verify: cd kit-root && sha256sum -c SHA256SUMS.txt)
```

## Binary download

Prebuilt binary `binary/tela` (40,862,112 B, ELF aarch64 PIE · sm_110 · `-cudart=shared`) is distributed via this branch's **Releases**:

| File | Size | sha256 |
|---|---|---|
| `tela` | 40,862,112 B | `1e0712f78159e9c159b2fa500a1167cbbc455e92227c89a1c5ef621e8060e633` |

After download, verify:

```bash
sha256sum -c SHA256SUMS.txt
```

## Hardware / software prerequisites (board side)

- **Thor-U class**: NVIDIA DRIVE Thor · aarch64 · **sm_110** · 58–64G unified memory (32G boards cannot run the video line)
- Hugepages `vm.nr_hugepages=25600` (50G) sysctl boot-persistent + clean reboot; data partition free ≥80G
- Driver CUDA 13.x (R620 branch); older driver → `LD_LIBRARY_PATH` compat shim
- For self-build: CUDA 13.0+ / cuDNN 9.20+ (sm_110 tcgen05 SDPA) / CMake 3.31+ / Ninja / g++ 13+

## Where to get runtime dependencies

| Dependency | Source |
|---|---|
| libcudnn.so.9 family | PyPI `nvidia-cudnn-cu13` aarch64 wheel (or NVIDIA official), unpack to `$TELA_ROOT/lib/` |
| libnvrtc.so.13 + builtins | PyPI `nvidia-cuda-nvrtc` wheel; then `ln -sf libnvrtc-builtins.so.13.0.88 libnvrtc-builtins.so.13.0` |
| libcudart.so.13 + libcublasLt.so.13 + compat shim | CUDA 13.5.37 official runtime wheel + `cuda-compat-orin` deb |
| ffmpeg / ffprobe | Build yourself or use a static build kit (not bundled here to save size) |
| Weights (8 files 66.7G) | **Pull from HF** (not in this branch): `weights-info/WEIGHTS-MANIFEST.md`, byte-verified coordinates |
| tela source | Upstream public: `github.com/sfumato-ai/tela` tag `v0.5.1` |

## Quick start

```bash
# 1. Place weights (pull per WEIGHTS-MANIFEST.md HF coordinates)
# 2. Configure hugepage pool
sudo sysctl -w vm.nr_hugepages=25600
# 3. Start service (see docs/usage-api.md and scripts/board/serve-tela-thor.sh)
./tela serve --models "$TELA_ROOT/models" --checkpoint ... --listen 0.0.0.0:8765
# 4. Health check
curl http://127.0.0.1:8765/health
```

Full API reference (image / video / memory management / common errors): [`docs/usage-api.md`](docs/usage-api.md).

## License & attribution

- Upstream [sfumato-ai/tela](https://github.com/sfumato-ai/tela) v0.5.1 — Sfumato Source-Available Community License v1.0
- Thor port overlay — MIT (© 2026 promisezackr), see `docs/thor-u-port/LICENSE`
- Third-party notices — `docs/THIRD_PARTY_NOTICES.txt` (CUTLASS BSD-3 etc.)
- Weights — their original licenses (MiniMax H3 Community License Agreement etc., see HF pages)