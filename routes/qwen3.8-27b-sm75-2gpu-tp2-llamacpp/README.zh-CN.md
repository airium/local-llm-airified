# Qwen3.8-27B · 2× RTX 2080 Ti 22 GiB NVLink（TP2，llama.cpp）

[English](README.md) · 简体中文 · [返回主文档](../../README.zh-CN.md)

面向**双卡 NVLink RTX 2080 Ti 22 GiB** 的 **Qwen3.8-27B Q8_0** 张量并行（`--split-mode tensor`）llama.cpp 部署路线：保留 8-bit 目标权重与 262,144 上下文 8-bit KV、共享目标输出头的原版 Q8_0 DFlash2 推测解码、GPU 视觉（64–4096 视觉 token）以及 GPU/RAM/SSD 自动分级持久化前缀缓存。

## 目标配置

| 组件 | 默认值 |
| --- | --- |
| 推理引擎 | 锁定版 `llama.cpp`（`5aeac37a`）+ [7 项 SM75/TP/缓存补丁](../../engines/llama-cpp/patches/README.md) |
| 目标模型 | [OrcaRouter Qwen3.8-27B-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored-GGUF)，**Q8_0** |
| 目标 KV 缓存 | **Q8_0 K 与 V**，**262,144 tokens** |
| 推测解码 | [Inco Qwen3.8-27B-DFlash2 GGUF](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF)，**Q8_0**，共享目标头，**3 个候选** |
| 视觉编码 | GPU（`CUDA0`）；每图 **64–4096 视觉 token** |
| 批处理 | 目标微批 **1024**、逻辑批 **2048**、草稿微批 **64** |
| 会话复用 | 自动分级持久化前缀缓存（GPU + 内存 + SSD） |
| 实用主机内存 | 推理可用内存 **>= 14 GiB**（含默认 512 MiB 缓存缓冲） |

## 实测性能

在双卡 NVLink RTX 2080 Ti 22 GiB 上两次冷启动顺序运行的中位数：**32,768 或 131,072 冷输入 token，1,024 自然输出 token**，贪心采样，正常 EOS，无前缀复用（`预填充 / 解码` tok/s）。

| 路线 | 峰值显存 (GiB) | 4.2 MP 图像 | 32K 代码 | 128K 代码 | 32K 文本 | 128K 文本 |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| 原版 llama.cpp，Q8/Q8 KV/256K，MTP3 | 42.0 | OOM | 941.7 / 65.3 | 633.4 / 44.2 | 939.1 / 49.9 | 631.8 / 35.3 |
| 原版 llama.cpp，Q8/Q8 KV/256K，Q4 DFlash2-3 | 41.4 | PASS | 944.0 / 71.0 | 652.5 / 49.1 | 942.8 / 51.3 | 650.9 / 38.4 |
| **本路线：Q8/Q8 KV/256K，Q8 DFlash2-3** | **41.3** | PASS | **1,148.1 / 73.3** | **793.9 / 63.2** | **1,144.9 / 55.4** | **793.2 / 49.8** |
| vLLM 参考：FP8/FP8 KV/220K，MTP3 | 41.6 | PASS | 1,361.3 / 62.2 | 915.6 / 58.9 | 1,368.7 / 49.9 | 915.1 / 48.1 |

### 重启与切换会话延迟（实测 SSD 物理读取）

| 输入长度 | 文本 TTFT：冷启动 → SSD 恢复 | 代码 TTFT：冷启动 → SSD 恢复 |
| --- | ---: | ---: |
| 32K | 28.75 s → **2.80 s** | 28.36 s → **2.86 s** |
| 128K | 165.47 s → **7.26 s** | 165.41 s → **6.93 s** |

## 下载权重

```bash
MODEL_ROOT="$(pwd)/../models"
mkdir -p "$MODEL_ROOT"

hf download orcarouter/Qwen3.8-27B-Uncensored-GGUF \
  Qwen3.8-27B-Uncensored-Q8_0.gguf \
  mmproj-Qwen3.8-27B-Uncensored-f16.gguf \
  --local-dir "$MODEL_ROOT/orcarouter/Qwen3.8-27B-Uncensored-GGUF"

hf download incoai/Qwen3.8-27B-DFlash2-GGUF \
  Qwen3.8-27B-DFlash2-Q8_0.gguf \
  --local-dir "$MODEL_ROOT/incoai/Qwen3.8-27B-DFlash2-GGUF"
```

## 构建与启动

```bash
python3 tools/setup_sources.py --engine llama-cpp
bash build.sh --route qwen3.8-27b-sm75-2gpu-tp2-llamacpp

cp routes/qwen3.8-27b-sm75-2gpu-tp2-llamacpp/config.env.example \
   routes/qwen3.8-27b-sm75-2gpu-tp2-llamacpp/config.env
# 按需修改 GPU_DEVICES、HOST、PORT、KV_CACHE_DIR

bash launcher.sh --route qwen3.8-27b-sm75-2gpu-tp2-llamacpp --print-config
bash launcher.sh --route qwen3.8-27b-sm75-2gpu-tp2-llamacpp
```

### 配置档（Profiles）

| 配置档 | 说明 |
| --- | --- |
| `tp-q8kv-262144-q8draft-sharedhead-gpuvision-u1024` *（默认）* | TP2，`U1024/B2048/D64`，Q8 共享头 DFlash2-3，GPU 视觉，持久化缓存。 |
| `tp-q8kv-262144-q8draft-sharedhead-gpuvision-u512` | TP2，`U512/B2048/D128`，Q8 共享头 DFlash2-3，GPU 视觉，持久化缓存。 |
| `tp-q8kv-262144-q4draft-sharedhead-gpuvision-u512` | 使用 `Q4_K_M` 共享头 DFlash2-3 的 TP2 回退档。 |
| `layer-q8kv-262144-q8draft-gpuvision` | 非 NVLink 按层切分（`35,31`）历史回退档。 |

### 模型与量化切换

可在 `config.env`、Git 忽略的同级 `CONFIG_FILE=config.<variant>.env` 或调用方环境变量中覆盖 `TARGET_MODEL`、`VISION_MODEL` 或 `DRAFT_MODEL`（裸相对路径自动在 `MODEL_ROOT` 下解析；SSD 前缀缓存已按模型标识做哈希隔离）。[`config.env.example`](config.env.example) 已内置以下已验证注释块：
- **Unsloth `Qwen3.8-27B-Q8_0`**（`27.1 GiB`）：配合 `DRAFT_QUANT=Q4_K_M` + `UBATCH=512` 通过完整 256K 验证（单卡 `CUDA1` 草稿剩余约 `1,058 / 866 MiB`）。
- **Unsloth `Qwen3.8-27B-UD-Q8_K_XL`**（`29.3 GiB`，含 53 个 `BF16` 张量）：经 SM75 FP32 兼容回退验证，可在 `MAX_CONTEXT=196608` + `DRAFT_QUANT=Q4_K_M` + `UBATCH=512` 或 `262144` + `DRAFT_ENABLED=0` 下稳定运行。

### 可选偏代码调优

如需将 32K 代码解码提升约 **+11%**（代价为预填充略降、文本解码约降 20%），在 `config.env` 中同时修改以下四项：

```dotenv
UBATCH=1280
BATCH=2560
DRAFT_UBATCH=256
DRAFT_TOKENS=6
```
