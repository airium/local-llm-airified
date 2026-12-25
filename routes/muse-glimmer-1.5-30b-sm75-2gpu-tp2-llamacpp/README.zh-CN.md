# Muse Glimmer 1.5 30B · 双卡 RTX 2080 Ti 22 GiB NVLink（TP2，llama.cpp）

[English](README.md) · 简体中文 · [返回主指南](../../README.zh-CN.md)

面向 **双卡 NVLink RTX 2080 Ti 22 GiB** 的 **Muse Glimmer 1.5 30B `Q8_0`** 张量并行（`--split-mode tensor`）`llama.cpp` 部署方案：保留约 8-bit 目标权重（`27.58 GiB`）、融合 `Q8_0` KV（默认 **262,144** 上下文，支持扩至 **384K** GPU 视觉或 **512K** CPU/关闭视觉）、共享输出头 `Q8_0` DFlash2-7 推测解码、完整 **4.2 MP** GPU 视觉（`64–4096` 视觉 token）以及跨重启 SSD 前缀缓存（`--cache-disk`）。

## 目标配置

| 组件 | 默认值 |
| --- | --- |
| 引擎 | 锁定 `llama.cpp`（[`38eff1303`](https://github.com/ggml-org/llama.cpp/tree/38eff1303a14f3a2e8fd0f8a3258622b5d633299)）+ [5 个 SM75/TP2/GQA-16/DFlash2 补丁](../../engines/llama-cpp/patches-38eff1303/README.md) |
| 目标模型 | [AtomicChat Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF)，**Q8_0**（`27.58 GiB`，52 层：39 SWA-2048 + 13 全局，32 Q / 2 KV = 16:1 GQA） |
| 目标 KV 缓存 | **Q8_0 K/V**，默认 **262,144 token**（另提供无损 `F16` KV 配置档） |
| 推测解码 | `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`（`2.76 GiB`），在 `CUDA1` 上共享目标输出头与词嵌入，**7 个候选**（8 token 目标验证 = 精确 2 个 FA tile） |
| 视觉 | `mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf`（`3.58 GiB`），GPU（`CUDA0`），**64–4096 视觉 token/图** |
| 批处理 | 目标微批 **1024**，逻辑批 **2048**，草稿微批 **64** |
| 会话复用 | 上游 `--cache-disk` + `--cache-ram 8192`（淘汰与优雅退出自动落盘 + 损坏文件自动恢复） |
| 实用主机内存 | 可用 **>= 32 GiB**（含 8 GiB `--cache-ram` 时约 **38 GiB**；进程 mmap 权重 RSS 约 28.3 GiB） |

## 性能

双卡 RTX 2080 Ti 22 GiB NVLink 串行无竞争、两次独立新进程均值（两次运行输出 100% 逐位一致）：**32,768 或 131,072 冷输入 token + 1,024 自然输出 token**，贪心采样，正常 EOS，无前缀复用（`预填充 / 解码` token/s，全程加载 `64–4096` GPU 视觉）。

| 路线（`262K` 上下文，GPU 视觉 `64–4096`） | 峰值显存（`GPU0 / GPU1`） | 4.2 MP OCR | 32K 代码 | 128K 代码 | 32K 文章 | 128K 文章 |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| 原版 `38eff1303`，TP2 + DFlash2 | — | 崩溃 | *启动断言失败（`SPLIT_AXIS_0`）* | — | — | — |
| 原版 `38eff1303`，TP2 仅目标（`Q8_0` KV） | 20.35 / 15.27 GiB | PASS | 1,339.2 / 29.71 | 1,072.3 / 24.09 | 1,327.5 / 29.70 | 1,071.7 / 24.09 |
| 原版 `38eff1303`，层切分（`0.47,0.53`）* + Q8 DFlash2-7 | 20.64 / 21.33 GiB（仅余 `174 MiB`） | PASS | 936.8 / 36.01 | 766.4 / 33.61 | 955.8 / 24.09 | 767.0 / 23.00 |
| Airified TP2 仅目标（`Q8_0` KV，无草稿） | 20.22 / 15.13 GiB | PASS | 1,367.5 / 32.17 | 1,149.8 / 31.25 | 1,361.5 / 32.17 | 1,149.5 / 31.26 |
| **本路线：TP2 + `Q8_0` KV + Q8 DFlash2-7（默认）** | **20.48 / 18.12 GiB**（余 `1,040 / 3,464 MiB`） | **PASS**（`18.3 s`） | **1,340.5 / 73.42** | **1,142.0 / 67.28** | **1,338.6 / 50.67** | **1,142.2 / 46.53** |
| *可选 `F16` KV 配置档：TP2 + `F16` KV + Q8 DFlash2-7* | *21.27 / 18.90 GiB*（余 `236 / 2,662 MiB`） | *PASS（`17.6 s`）* | *1,351.0 / 77.09* | *1,150.3 / 79.74* | *1,348.2 / 47.06* | *1,149.6 / 44.35* |

*\*原版层切分在默认 `-ts 1,1` 加载 GPU 视觉时会于 `CUDA0` OOM（`22,008 MiB`）；即便手动调整为 `0.47,0.53`，本 TP2 路线仍在**解码快 2.00×–2.10×**、**预填充快 40–49%** 的同时在 GPU 1 多留出 **+3.29 GiB** 空闲显存。*

### 重启前缀复用延迟（已验证 NVMe SSD 读取，`--cache-disk`）

| 负载 | 冷启动 TTFT / 总耗时 | 新进程 SSD 恢复 | 复用 token | SSD 读取耗时 / 体积 | 一致性 |
| --- | ---: | ---: | ---: | ---: | :---: |
| 32K 代码（`32,768` tok） | 27.85 s | **0.64 s**（提速 `43×`） | 32,763 / 32,768 | `0.14 s`（`466 MiB`） | 逐位一致 |
| 128K 代码（`131,072` tok） | ~115 s | **1.41 s**（提速 `81×`） | 131,067 / 131,072 | `0.39 s`（`1,131 MiB`） | 逐位一致 |
| 4.2 MP 图像（`2560×1600`，`4,166` tok） | 18.24 s | **5.46 s**（提速 `3.3×`） | 4,161 / 4,166 | `0.06 s`（`197 MiB`） | OCR 精确一致 |

损坏或截断的 `.cache` 文件会在加载时自动清理并无错回退到冷预填充。

## 上下文长度拐点（`MAX_CONTEXT`）

Muse Glimmer 1.5 原生支持最高 **1,048,576** 上下文，默认保持 **262,144**（256K）。双卡 22 GiB RTX 2080 Ti 实测边界（`U1024/B2048`，`Q8_0` DFlash2-7）：

| `MAX_CONTEXT` | KV 格式 | `VISION_MODE` | 峰值显存（`GPU0 / GPU1`） | 空闲显存（`GPU0 / GPU1`） | 状态 |
| ---: | :---: | :---: | ---: | ---: | :---: |
| **262,144（256K，默认）** | `Q8_0` | `gpu`（`64–4096`） | 20.48 / 18.12 GiB | 1,040 / 3,464 MiB | **PASS**（4.2 MP OCR + 256K 针测试 `MUSE-ORBIT-9421`） |
| **393,216（384K）** | `Q8_0` | `gpu`（`64–4096`） | 21.05 / 18.78 GiB | 458 / 2,780 MiB | **PASS** |
| 524,288（512K） | `Q8_0` | `gpu`（`64–4096`） | — | — | **OOM**（`mmproj` 1.43 GiB CUDA0 计算缓冲不足） |
| **524,288（512K）** | `Q8_0` | `cpu` 或 `off` | 16.71 / 19.53 GiB | 4,906 / 2,018 MiB | **PASS** |
| 262,144（256K） | `F16` | `gpu`（`64–4096`） | 21.27 / 18.90 GiB | 236 / 2,662 MiB | **PASS**（4.2 MP OCR，GPU 0 余量较紧） |
| 393,216（384K） | `F16` | `cpu` 或 `off` | 17.06 / 19.90 GiB | 4,540 / 1,638 MiB | **PASS** |
| 524,288（512K） | `F16` | `cpu` 或 `off` | 18.13 / 20.95 GiB | 3,452 / 564 MiB | **PASS** |

## 下载权重

```bash
MODEL_ROOT="$(pwd)/../models"
mkdir -p "$MODEL_ROOT"

hf download AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF \
  Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf \
  mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf \
  dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --local-dir "$MODEL_ROOT/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
```

*（可选 `Q4_0` 草稿模型 `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` 可在 `CUDA1` 节省 `1.29 GiB`，但解码降低 `-6% ~ -11%`。）*

## 构建与启动

```bash
# 拉取锁定的 llama.cpp 38eff1303 工作树（不影响 Qwen3.8-27B 的 5aeac37a 锁定版本）：
python3 tools/setup_sources.py \
  --manifest routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/upstream.json

# 构建到 build/llama-cpp/sm75-muse-glimmer/：
bash build.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp

cp routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/config.env.example \
   routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/config.env
# 按需编辑 GPU_DEVICES、HOST、PORT、MAX_CONTEXT、KV_CACHE_DIR

bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp --print-config
bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp
```

### 配置档

| 配置档 | 说明 |
| --- | --- |
| `tp-q8kv-262144-q8draft-sharedhead-gpuvision-u1024` *（默认）* | TP2，`U1024/B2048/D64`，融合 `Q8_0` KV，共享头 `Q8_0` DFlash2-7，GPU 视觉（`64–4096`），`--cache-disk`。 |
| `tp-f16kv-262144-q8draft-sharedhead-gpuvision-u1024` | TP2，无损 `F16` KV，共享头 `Q8_0` DFlash2-7，GPU 视觉（GPU 0 剩余 `236 MiB`）。 |
| `tp-q8kv-262144-q4draft-sharedhead-gpuvision-u1024` | TP2 + `Q4_0` 共享头 DFlash2-7（GPU 1 多出 `+1.29 GiB` 余量）。 |
| `layer-q8kv-262144-q8draft-gpuvision` | 非 NVLink 层切分（`0.47,0.53`）备选方案。 |

### Harmony 思考通道与持久化缓存说明

- **思考模式：** Muse Glimmer 1.5 使用 Harmony 思考通道（`to=self` / `to=user`），建议保持 `REASONING=auto`（默认），由 `--jinja` 原生模板处理；在开启思考时请给足 `max_tokens` 以免输出停留在 `reasoning_content`。
- **磁盘缓存大小：** 上游 `--cache-disk` 会在 `--cache-ram` 淘汰或收到 `SIGTERM` 优雅退出时落盘。建议保持 `KV_CACHE_RAM_MIB >= 4096`（默认 `8192`），确保 128K–256K 会话状态（约 `1.1–2.0 GiB`）先进入 RAM 缓存再完整持久化到 SSD。
