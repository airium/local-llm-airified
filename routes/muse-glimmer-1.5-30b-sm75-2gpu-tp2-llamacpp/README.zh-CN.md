# Muse Glimmer 1.5 30B · 双卡 RTX 2080 Ti 22 GiB NVLink（TP2，llama.cpp）

[English](README.md) · 简体中文 · [返回主指南](../../README.zh-CN.md)

面向 **双卡 NVLink RTX 2080 Ti 22 GiB** 的 **Muse Glimmer 1.5 30B `Q8_0`** 张量并行（`--split-mode tensor`）`llama.cpp` 部署方案，双卡显存近似完全均衡：约 8-bit 目标权重（`27.58 GiB`）、融合 `Q8_0` KV（默认 **262,144** 上下文，支持扩至 **384K–512K** GPU 视觉或 **896K–1M** CPU/关闭视觉）、固定 **TP2** 共享输出头 `Q8_0` DFlash2-7 推测解码、固定 **PP2** 层切分 **4.2 MP** GPU 视觉（`64–4096` 视觉 token）、可选 `PARALLEL=2` 统一 KV 并发以及跨重启 SSD 前缀缓存（`--cache-disk`）。

## 目标配置

| 组件 | 默认值 |
| --- | --- |
| 引擎 | 锁定 `llama.cpp`（[`38eff1303`](https://github.com/ggml-org/llama.cpp/tree/38eff1303a14f3a2e8fd0f8a3258622b5d633299)）+ [7 个 SM75/TP2/PP2/GQA-16/DFlash2 补丁](../../engines/llama-cpp/patches-38eff1303/README.md) |
| 目标模型 | [AtomicChat Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF)，**Q8_0**（`27.58 GiB`，52 层：39 SWA-2048 + 13 全局，32 Q / 2 KV = 16:1 GQA） |
| 目标 KV 缓存 | **Q8_0 K/V**，默认 **262,144 token**（另提供无损 `F16` KV 配置档） |
| 推测解码 | `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`（`2.76 GiB`），固定 **TP2** 跨双卡并行（每卡切分 `1,183 MiB` 权重、共享目标输出头与词嵌入、GPU 设备特征直传、共享 NCCL 通信器），**7 个候选**（8 token 目标验证 = 精确 2 个 FA tile） |
| 视觉 | `mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf`（`3.58 GiB`），固定 **PP2** 双卡层切分（`CUDA0,CUDA1`：`1,845 / 1,826 MiB`），**64–4096 视觉 token/图** |
| 批处理与并发 | 目标微批 **1024**，逻辑批 **2048**，草稿微批 **64**，默认 `PARALLEL=1`（`PARALLEL=2` 自动启用 `--kv-unified`） |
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
| **本路线：TP2 + `Q8_0` KV + TP2 Q8 DFlash2-7 + PP2 GPU 视觉（默认）** | **20.34 / 20.55 GiB**（余 `1,182 / 968 MiB`） | **PASS**（`18.3 s`） | **1,344.6 / 73.12** | **1,143.5 / 66.13** | **1,345.6 / 50.80** | **1,142.9 / 45.67** |
| *可选 `F16` KV 配置档：TP2 + `F16` KV + TP2 Q8 DFlash2-7 + PP2 GPU 视觉* | *21.13 / 21.33 GiB*（余 `380 / 168 MiB`） | *PASS（`18.8 s`）* | *1,349.8 / 75.89* | *1,148.4 / 78.07* | *1,352.2 / 46.50* | *1,148.4 / 43.84* |

*\*原版层切分在默认 `-ts 1,1` 加载 GPU 视觉时会于 `CUDA0` OOM（`22,008 MiB`）；即便手动调整为 `0.47,0.53`，本均衡 TP2/PP2 路线仍实现**解码快 1.97×–2.11×**、**预填充快 41–49%**，同时双卡显存差值缩小至 `~162–214 MiB`（纯文本剩余 `1,262 / 1,100 MiB`，4.2 MP OCR 剩余 `1,182 / 968 MiB`）。*

### 双路并发（`PARALLEL=2`，`--kv-unified`）

设置 `PARALLEL=2` 后自动开启 `--kv-unified`，两路请求在双卡均衡显存下共享总 KV 池：
- **短提示并发解码（C=2）：** `256K` + PP2 GPU 视觉下总解码 **`149.1 tok/s`**（`20.31 / 20.50 GiB`，余 `1,212 / 1,024 MiB`）；`512K` + CPU 视觉下总解码 **`144.6 tok/s`**（`18.60 / 18.77 GiB`，余 `2,968 / 2,792 MiB`）——较单路短提示（`94.0 tok/s`）提升 **+54%–59%**。
- **冷启动 32K/128K 双路并发波次（`512K` 统一 KV，`VISION_MODE=cpu`，每路 `1,024` 输出，`0` 缓存命中）：** `32K 代码` **`69.1 s`**（较两次串行快 `1.11×`）、`32K 文章` **`77.8 s`**（快 `1.15×`）、`128K 代码` **`284.2 s`**、`128K 文章` **`291.0 s`**，峰值显存 **`18.61 / 18.78 GiB`**（余 `2,954 / 2,780 MiB`）。

### 重启前缀复用延迟（已验证 NVMe SSD 读取，`--cache-disk`）

| 负载 | 冷启动 TTFT / 总耗时 | 新进程 SSD 恢复 | 复用 token | SSD 读取耗时 / 体积 | 一致性 |
| --- | ---: | ---: | ---: | ---: | :---: |
| 32K 代码（`32,768` tok） | 27.85 s | **0.64 s**（提速 `43×`） | 32,763 / 32,768 | `0.14 s`（`466 MiB`） | 逐位一致 |
| 128K 代码（`131,072` tok） | ~115 s | **1.41 s**（提速 `81×`） | 131,067 / 131,072 | `0.39 s`（`1,131 MiB`） | 逐位一致 |
| 4.2 MP 图像（`2560×1600`，`4,166` tok，PP2 GPU 视觉） | 18.40 s | **5.57 s**（提速 `3.3×`） | 4,161 / 4,166 | `0.06 s`（`197 MiB`） | 逐位一致 |

损坏或截断的 `.cache` 文件会在加载时自动清理并无错回退到冷预填充。

## 上下文长度拐点（`MAX_CONTEXT`）

Muse Glimmer 1.5 原生支持最高 **1,048,576** 上下文，默认保持 **262,144**（256K）。双卡 22 GiB RTX 2080 Ti 实测均衡边界（`U1024/B2048`，TP2 DFlash2-7 + PP2 GPU 视觉）：

| `MAX_CONTEXT` | KV / 草稿 | `VISION_MODE` | 峰值显存（`GPU0 / GPU1`） | 空闲显存（`GPU0 / GPU1`） | 状态 |
| ---: | :---: | :---: | ---: | ---: | :---: |
| **262,144（256K，默认）** | `Q8_0` / `Q8_0` | `gpu` PP2（`64–4096`） | 20.34 / 20.55 GiB | 1,182 / 968 MiB | **PASS**（4.2 MP OCR + 256K 针测试 + `PARALLEL=2`） |
| **393,216（384K）** | `Q8_0` / `Q8_0` | `gpu` PP2（`64–4096`） | 21.09 / 21.30 GiB | 420 / 206 MiB | **PASS**（4.2 MP OCR `18.6 s`） |
| 524,288（512K） | `Q8_0` / `Q8_0` | `gpu` PP2（`64–4096`） | — | — | **OOM**（GPU 0 约差 `260 MiB`） |
| **524,288（512K）** | `Q8_0` / `Q8_0` | `gpu` PP2（`IMAGE_MAX_TOKENS=2048`） | 21.03 / 21.22 GiB | 476 / 280 MiB | **PASS**（4.2 MP OCR `9.5 s`） |
| **524,288（512K）** | `Q8_0` / `Q4_0` | `gpu` PP2（`64–4096`） | 21.13 / 21.30 GiB | 374 / 208 MiB | **PASS**（4.2 MP OCR `18.7 s`） |
| **524,288（512K）** | `Q8_0` / `Q8_0` | `cpu` 或 `off`（`PARALLEL=2`） | 18.60 / 18.77 GiB | 2,968 / 2,792 MiB | **PASS**（C=2 解码 `144.6 tok/s`） |
| **786,432（768K）** | `Q8_0` / `Q8_0` | `cpu` 或 `off` | 20.02 / 20.17 GiB | 1,512 / 1,362 MiB | **PASS** |
| **917,504（896K）** | `Q8_0` / `Q8_0` | `cpu` 或 `off` | 20.77 / 20.91 GiB | 750 / 600 MiB | **PASS** |
| **1,048,576（1M）** | `Q8_0` / `Q4_0` | `cpu` 或 `off` | 20.81 / 20.91 GiB | 704 / 604 MiB | **PASS**（完整原生 1M 上下文） |
| 262,144（256K） | `F16` / `Q8_0` | `gpu` PP2（`64–4096`） | 21.13 / 21.33 GiB | 380 / 168 MiB | **PASS**（4.2 MP OCR `18.8 s`） |

## 模型与量化切换

本路线支持通过 `config.env`、同级 `CONFIG_FILE=config.<variant>.env` 或调用方环境变量（`TARGET_MODEL`、`VISION_MODEL`、`DRAFT_MODEL`）自由切换任意标准 Muse Glimmer 1.5 GGUF 权重与量化（`Q8_0`、`Q6_K`、`Q6_K_P`、`Q5_K_M`、`Q4_K_M`、`UD-*`、`IQ4_*` 等）。裸相对路径自动在 `MODEL_ROOT` 下解析，`tools/gguf_preflight.py` 会在启动前做轻量头部预检，而补丁 04（`GGML_CUDA_SM75_MMVQ_MAX_N=auto`）覆盖全部 18 种 MMQ 量化类型的 Turing SM75 实测阈值（使 `Q4_K_M` 端到端 32K 代码解码提升 **+40.3%**、`Q6_K` 提升 **+48.4%**）。非原生 `BF16` 与 `NVFP4` 张量（如 Unsloth `dflash-BF16` / `dflash-NVFP4`）也通过兼容回退路径正常运行（不做 SM75 专项优化）。

### 已验证变体实测（262K `Q8_0` KV，TP2 DFlash2-7，PP2 GPU 视觉 `64–4096`，冷输入 1,024 自然输出）

| 变体（`TARGET` · `DRAFT` · `MMPROJ`） | 32K 代码 | 128K 代码 | 32K 文章 | 128K 文章 | 峰值显存（`GPU0 / GPU1`） | 4.2 MP OCR |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Unsloth `Q8_0`** · `unsloth/dflash-Q8_0` · `mmproj-Q8_0` *（推荐视觉投影）* | **1,342.4 / 76.09** | **1,139.6 / 61.47** | **1,346.1 / 50.64** | **1,139.2 / 38.40** | **19.78 / 20.00 GiB**（余 `1,760 / 1,534 MiB`）* | **PASS（`10.7 s`）** |
| **AtomicChat Uncensored `Q8_0`** *（默认）* · `AtomicChat/dflash-Q8_0` · `mmproj-F16` | **1,344.6 / 73.12** | **1,143.5 / 66.13** | **1,345.6 / 50.80** | **1,142.9 / 45.67** | 20.34 / 20.55 GiB（余 `1,182 / 968 MiB`） | **PASS（`14.6 s`）** |
| **AtomicChat Uncensored `Q4_K_M`**（`15.8 GiB`）· `AtomicChat/dflash-Q8_0` · `mmproj-F16` | **1,249.4 / 86.31** | **1,066.9 / 78.26** | **1,249.3 / 56.42** | **1,067.5 / 52.91** | **14.84 / 15.07 GiB**（余 `6,818 / 6,580 MiB`） | PASS |
| **HauhauCS Aggressive `Q6_K_P`**（`24.6 GiB`）· `HauhauCS/dflash-Q8_0` · `mmproj-f16` | 1,255.3 / 69.46 | 1,076.2 / 62.64 | 1,260.4 / 48.74 | 1,077.4 / 46.13 | 19.00 / 19.31 GiB（余 `2,562 / 2,236 MiB`） | **PASS（`15.3 s`）** |
| **HauhauCS Aggressive `Q6_K_P`** · `HauhauCS/dflash-Q4_K`（`1.53 GiB`）· `mmproj-f16` | 1,252.4 / 70.35 | 1,075.9 / 62.70 | 1,259.3 / 48.68 | 1,076.4 / 44.19 | 18.33 / 18.60 GiB（余 `3,242 / 2,966 MiB`） | PASS |
| **Abiray Abliterated `Q6_K`**（`21.9 GiB`）· `AtomicChat/dflash-Q8_0` · `mmproj-BF16` | 1,197.5 / 73.85 | 1,032.2 / 67.38 | 1,201.7 / 49.15 | 1,032.9 / 50.05 | 17.68 / 17.96 GiB（余 `3,906 / 3,622 MiB`） | **PASS（`14.5 s`）** |
| *Abiray Abliterated `Q6_K` 无草稿（`DRAFT_ENABLED=0`）* · `mmproj-BF16` | *1,210.6 / 33.73* | *1,032.9 / 25.46* | *1,208.5 / 33.69* | *1,033.3 / 25.46* | *15.67 / 15.72 GiB（余 `5,970 / 5,912 MiB`）* | *PASS* |

*\*Unsloth `Q8_0` 纯文本速度在 `mmproj-BF16`（`20.43 / 20.66 GiB`）下测得；改用 `unsloth/mmproj-Q8_0`（`1.91 GiB`）可让 4.2 MP PP2 OCR **快 29%**（`10.73 s` vs `14.53–14.57 s`，输出同样为 `ORBIT 7319`），同时每卡多释放 **`+730 MiB`** 显存（峰值 `20,254 / 20,480 MiB`，余 `1,760 / 1,534 MiB`）。`unsloth/mmproj-Q4_K_M`（`1.55 GiB`）同样通过 OCR（`11.44 s`，余 `1,958 / 1,696 MiB`）。*

以上 5 组已验证变体均已作为注释预设写入 [`config.env.example`](config.env.example)，取消注释即可切换。如需在不修改 `config.env` 的情况下在日常模型（Unsloth）与无审查模型（AtomicChat）间切换，可新建 Git 忽略的同级文件 `routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/config.atomic.env`：

```bash
source "${ROUTE_DIR}/config.env"
TARGET_MODEL=AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf
VISION_MODEL=AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf
DRAFT_MODEL=AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf
SERVED_NAME=muse-glimmer-1.5-30b-atomic-q8
```

随后直接按需启动，共用同一 `--cache-disk` 目录（按模型/视觉/草稿标识自动隔离缓存）：

```bash
bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp                             # 默认 config.env
CONFIG_FILE=config.atomic.env bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp
```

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

*（可选 `Q4_0` 草稿模型 `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` 在 TP2 下每卡再省约 `670 MiB`——可解锁 `512K` + 4,096 token PP2 GPU 视觉或 CPU 视觉下完整 `1M` 上下文，解码降低 `-6% ~ -11%`。）*

## 构建与启动

```bash
# 拉取锁定的 llama.cpp 38eff1303 工作树（不影响 Qwen3.8-27B 的 5aeac37a 锁定版本）：
python3 tools/setup_sources.py \
  --manifest routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/upstream.json

# 构建到 build/llama-cpp/sm75-muse-glimmer/：
bash build.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp

cp routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/config.env.example \
   routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/config.env
# 按需编辑 GPU_DEVICES、HOST、PORT、MAX_CONTEXT、PARALLEL、VISION_MODE、KV_CACHE_DIR

bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp --print-config
bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp
```

### 配置档

| 配置档 | 说明 |
| --- | --- |
| `tp-q8kv-262144-q8draft-sharedhead-gpuvision-u1024` *（默认）* | TP2，`U1024/B2048/D64`，融合 `Q8_0` KV，TP2 共享头 `Q8_0` DFlash2-7，PP2 GPU 视觉（`64–4096`），`--cache-disk`。 |
| `tp-f16kv-262144-q8draft-sharedhead-gpuvision-u1024` | TP2，无损 `F16` KV，TP2 共享头 `Q8_0` DFlash2-7，PP2 GPU 视觉（剩余 `380 / 168 MiB`）。 |
| `tp-q8kv-262144-q4draft-sharedhead-gpuvision-u1024` | TP2 + TP2 `Q4_0` 共享头 DFlash2-7（每卡多出约 `670 MiB` 余量，支持 `512K` PP2 GPU 视觉或 `1M` CPU 视觉）。 |
| `layer-q8kv-262144-q8draft-gpuvision` | 非 NVLink 层切分（`0.47,0.53`）备选方案（单卡 `CUDA1` 草稿 / `CUDA0` 视觉）。 |

### Harmony 思考通道与持久化缓存说明

- **思考模式：** Muse Glimmer 1.5 使用 Harmony 思考通道（`to=self` / `to=user`），建议保持 `REASONING=auto`（默认），由 `--jinja` 原生模板处理；在开启思考时请给足 `max_tokens` 以免输出停留在 `reasoning_content`。
- **磁盘缓存大小：** 上游 `--cache-disk` 会在 `--cache-ram` 淘汰或收到 `SIGTERM` 优雅退出时落盘。建议保持 `KV_CACHE_RAM_MIB >= 4096`（默认 `8192`），确保 128K–256K 会话状态（约 `1.1–2.0 GiB`）先进入 RAM 缓存再完整持久化到 SSD。
