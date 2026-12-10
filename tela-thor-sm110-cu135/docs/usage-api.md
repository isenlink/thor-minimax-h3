# tela 服务调用口径（Thor sm_110 · v0.5.1 · 实测固化，已脱敏）

> 来源：板端实际运行进程 cmdline 固化（2026-12-08）+ 2026-12-10 实测调用验证。
> 本文不含板端真名/IP；路径用 `$TELA_ROOT` 占位（= 你的持久层部署目录，内含 tela、models/、tokenizer/、tools/、lib/）。

## 一、启动（三件套环境变量缺一不可）

```bash
export PATH="$TELA_ROOT/tools:$PATH"                       # ffmpeg/ffprobe 在内
export H3_CODEC_FFMPEG="$TELA_ROOT/tools/ffmpeg-7.0.2"     # 编解码器
export LD_LIBRARY_PATH="$TELA_ROOT/lib:$CUDA13_RT:$COMPAT" # cudnn9+nvrtc13 / cudart+cublasLt / compat垫片(驱动够新可省)

cd "$TELA_ROOT"
./tela serve \
  --models "$TELA_ROOT/models" \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors \
  --quant dit=int8 --quant attn=fp8 --quant text=int8 \
  --spark off --cuda-graph on --preload-codecs off \
  --tokenizer "$TELA_ROOT/tokenizer" \
  --listen 0.0.0.0:8765
```

大页池：`vm.nr_hugepages=25600`（50G）写入 sysctl 开机固化后**干净重启**（运行时热调重启即回退）。25600 为零 OOM 已验证安全值；51G（26112）曾在一块 58G 内存板致 TE 冷载全局 OOM（dmesg 取证），不建议。

健康检查：`curl http://127.0.0.1:8765/health` → `{"ok":true,"ready":true,...}`（冷载 45G 权重约 1-3 分钟，上限按 8 分钟设轮询）。

## 二、生图（图像线 = 启动后按请求 `model` 字段热切换 checkpoint，免重启）

```
POST /v1/images/generations
{
  "prompt": "<长 caption：主体+场景+镜头参数+皮肤/材质细节>",
  "size": "2048x2048",
  "model": "minimax-h3-image-int4.safetensors",
  "seed": 42, "steps": 6, "cfg": 1.0,
  "options": ["lora=none", "quant=dit=w4a8"],
  "response_format": "b64_json"
}
```

⚠️ **`options` 两项缺一不可**（实测铁律）：
- 缺 `quant=dit=w4a8` → HTTP 500（pre-quantized INT4 ckpt 校验失败，dit_weights.cpp:588）
- 缺 `lora=none` → 启动期视频 LoRA `:fold` 被拒

编辑：`POST /v1/images/edits`（multipart：`image` + `ref`）。

## 三、视频（T2V / I2V / 首尾帧）

```
POST /v1/videos            → 返回任务 id
GET  /v1/videos/{id}       → 轮询进度
GET  /v1/videos/{id}/content → 取成片（h264+aac）
DELETE /v1/videos/{id}     → 清理
```

- 对白写法：prompt 内嵌 `<d>[中文] 台词内容</d>`（角色说中文；32kHz 立体声原生音轨）
- I2V/成片依赖 **ffprobe 在 PATH**（tools/ 里已带）
- `--spark off`（稀疏注意力关）为当前固化口径；`--cuda-graph on` 全步整图回放

## 四、显存/内存管理

- `POST /free`：回笼驻留（约 12.7G）；引擎按 job 自动换入换出视频 DiT(int8)↔图像 DiT(int4)，视频+图像共存实测 OK（稳态 ≈44G / 50G 池）
- 同板**不要再叠** ComfyUI+Z-Image 类 20G+ 权重线（算术实锤必 OOM）

## 五、性能与质量参考（sm_110 板实测口径）

- 视频 768×448/124 帧端到端 ≈52s（Thor-U 移植版终局口径，详见 `docs/thor-u-port/README.md` 对照表）
- 生图 2048²/int4/6 步 ≈35s/张
- 质量：int4 生图复杂场景/中文文字渲染强；**人物/皮肤细节较 Q8/bf16 路线有可见劣化**（对照实验定谳）——人物敏感需求建议每 prompt 2-3 seed 挑优，或走更高精度量化路线
- 跨板确定性：图像线同 seed 跨板逐位一致（已验证）；视频线跨板不保证逐位一致（池大小→cuBLAS 算法选择）

## 六、常见报错对照

| 现象 | 原因/处置 |
|---|---|
| `driver version insufficient for runtime 13` | 板原生驱动为 CUDA12 系 → LD_LIBRARY_PATH 挂 compat 垫片（libcuda.so.1） |
| 生图 500（dit_weights） | options 缺 `quant=dit=w4a8` |
| 启动期 LoRA `:fold` 拒绝 | options 缺 `lora=none` |
| 掉速 ~16% | `vm.nr_hugepages` 被置 0/碎片化 → sysctl 固化 25600 + 干净重启 |
| 找不到 libnvrtc.so.13 | 板系统无 nvrtc13 → 用本包 runtime-libs/nvrtc/ 补传 |
