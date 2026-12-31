# Local LLM Airified

[English](README.md) · [简体中文](README.zh-CN.md)

面向 Turing（`SM75`，22 GiB RTX 2080 Ti）与多卡工作站的统一补丁式本地 LLM 部署套件，整合多个锁定版本的上游推理引擎（[Strata](https://github.com/Niko1221/Strata) 与 [llama.cpp](https://github.com/ggml-org/llama.cpp)），提供经过审查的 SM75/TP2/持久化补丁系列、按引擎隔离的构建目录、启动前 GPU 占用保护以及统一的交互式入口 [`launcher.sh`](launcher.sh)。

- **引擎目录** 位于 [`engines/`](engines/)（`engines/strata/` 与 `engines/llama-cpp/`），各自独立维护 `upstream.json`、有序 `patches/`、共享 `presets/` 及 `build.sh`。
- **部署路线** 位于 [`routes/`](routes/)，按 `<模型>-<硬件>-<拓扑>-<引擎>/` 命名（如 `qwen4-35b-sm75-2gpu-tp2-strata`、`qwen3.8-27b-sm75-2gpu-tp2-llamacpp`），便于同一模型与硬件并存不同引擎方案。

[路线与性能](#路线与性能) · [部署](#部署) · [启动器与配置](#启动器与配置) · [共享能力](#共享能力) · [故障排查](#故障排查)

## 路线与性能

下表全部路线均面向 **22 GiB RTX 2080 Ti（SM75）**、262,144 上下文（约 8-bit KV）、DFlash2 推测解码以及可跨重启的持久化前缀复用。

### Qwen4-35B-A3B（`Q8_0` · Strata `q4_lite`）

面向 [Unsloth Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)（**Q8_0**，经 `qwen4_split_gguf.py` 切出 40 层主干 + 分片 2 PLE）及 **RadixArk DFlash2 `q4_0-selq4`**（`213 MiB`、`--spec 6`、`--draft-conf 0.35`；Inco `q4_0-selq4` 在 `0.45` 下追平）。**64 GiB 内存**主机即可流畅运行（峰值内存约 54–57 GiB，零 swap）。

#### 单请求路线（1–2 张 GPU）

| 路线 | GPU / 拓扑 | 并发 | 32K 代码 | 128K 代码 | 32K 文章 | 128K 文章 | 峰值显存 / 内存 | 详细指南 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`qwen4-35b-sm75-2gpu-tp2-strata`** | 双卡 2080 Ti 22 GiB，NVLink `--tp 2`（100% 驻留 `5,120+5,120` 专家，零 doorbell） | 单请求 | **5,805.4 / 223.12** | **5,581.2 / 208.86** | **5,715.3 / 170.64** | **5,549.0 / 170.67** | 20.37 / 19.81 GiB · ~55.4 GiB | [README](routes/qwen4-35b-sm75-2gpu-tp2-strata/README.zh-CN.md) |
| **`qwen4-35b-sm75-1gpu-strata`** | 单卡 2080 Ti 22 GiB，独立运行（`--prefill 32768`、`--kv-grow`、`STRATA_DF2_HEAD=native`、5,362 槽位） | 单请求 | **3,544.7 / 177.30** | **3,336.1 / 156.86** | **3,412.7 / 129.46** | **3,320.1 / 125.77** | 20.81 GiB · ~54.2 GiB | [README](routes/qwen4-35b-sm75-1gpu-strata/README.zh-CN.md) |

#### 多副本并发路线（2+ 张 GPU，共享四节点 NUMA 内存 arena）

| 路线 | GPU / 拓扑 | 并发 | C=1 32K · 128K 代码（PP / TG） | C=2 32K 代码 · 文章（聚合 PP / 聚合 TG） | C=2 128K 代码 · 文章（聚合 PP / 聚合 TG） | 峰值显存 / 内存（`/dev/shm`） | 详细指南 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| **`qwen4-35b-sm75-dp-1gpu-strata`** *（双卡，`DP=2`）* | 2+ × 2080 Ti 22 GiB，`DP=N`（按 `--gpu` 自动扩展，无需 NVLink，32K，`--kv-grow`，原生 DF2 头） | **N 并发** | **3,485 / 156.8** · **3,291 / 164.5** | **6,671 / 348.0** · **6,801 / 254.4** | **6,524 / 341.2** · **6,516 / 232.9** | 20.81 GiB/卡 · ~57.2 GiB（`34.4 GiB`） | [README](routes/qwen4-35b-sm75-dp-1gpu-strata/README.zh-CN.md) |

### Qwen3.8-Flash-Next（`Q4_K_M` · Strata `flash_next`）

面向 [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF)（**Q4_K_M**、262,144 单元 INT8 KV、Strata **DFlash2** 草稿包 0.5 置信度）。

#### 单请求路线（1–2 张 GPU）

| 路线 | GPU / 拓扑 | 并发 | 32K 代码 | 128K 代码 | 32K 文章 | 128K 文章 | 峰值显存 / 内存 | 详细指南 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`qwen3.8fn-sm75-2gpu-tp2-strata`** *（默认）* | 双卡 2080 Ti 22 GiB，NVLink `--tp 2` *（含层切分备选）* | 单请求 | **3,333 / 121.25** | **3,288 / 122.80** | **3,412 / 106.34** | **3,302 / 102.74** | 20.86 / 20.91 GiB · ~113 GiB | [README](routes/qwen3.8fn-sm75-2gpu-tp2-strata/README.zh-CN.md) |
| **`qwen3.8fn-sm75-1gpu-strata`** | 单卡 2080 Ti 22 GiB，独立运行（`--prefill 32768`、`--kv-grow`） | 单请求 | **1,958 / 102.34** | **1,926 / 102.53** | **2,041 / 81.03** | **1,934 / 78.98** | 20.89 GiB · ~102 GiB | [README](routes/qwen3.8fn-sm75-1gpu-strata/README.zh-CN.md) |

#### 多副本并发路线（2+ 张 GPU，共享四节点 NUMA 内存 arena）

| 路线 | GPU / 拓扑 | 并发 | C=1 32K 代码（PP / TG） | C=2 32K · 128K（总 PP / 总 TG） | C=4 32K · 128K（耗时 · 总 PP · TG） | 峰值显存 / 内存 | 详细指南 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| **`qwen3.8fn-sm75-dp-1gpu-strata`** *（4 卡，`DP=4`）* | 2+ × 2080 Ti 22 GiB，`DP=N`（按 `--gpu` 自动扩展，无需 NVLink，32K，`--kv-grow`） | **N 并发** | **1,697.8 / 99.2** | **3,428 / 173.9** · **3,673 / 167.2** | **34.5 s**（6,671 · **310.0**）· **87.6 s**（7,171 · **296.0**） | 20.89 GiB/卡 · ~112 GiB | [README](routes/qwen3.8fn-sm75-dp-1gpu-strata/README.zh-CN.md) |
| *`qwen3.8fn-sm75-dp-1gpu-strata`（2 卡，`--gpu 3,2`）* | *双卡 2080 Ti 22 GiB，`DP=2`（同一路线）* | *2 并发* | *1,701.6 / 100.9* | ***3,405 / 175.3** · **3,692 / 169.9*** | *62.8 s（2,654 · 87.5×2）· 169.9 s（3,349 · 85.8×2）* | *20.89 GiB/卡 · ~103 GiB* | [README](routes/qwen3.8fn-sm75-dp-1gpu-strata/README.zh-CN.md) |
| **`qwen3.8fn-sm75-dp-tp2-strata`** *（4 卡，`DP=2 × TP=2`）* | 4+（偶数）× 2080 Ti 22 GiB，`DP=N/2 × TP=2`（NVLink 配对，16K 预填充） | **N/2 并发** | **3,288.9 / 127.7** | **6,327 / 236.3** · **6,425 / 227.4** | **40.2 s**（4,240 · 109.8×2）· **101.6 s**（5,618 · 109.6×2） | 20.91 GiB/卡 · ~104 GiB | [README](routes/qwen3.8fn-sm75-dp-tp2-strata/README.zh-CN.md) |

### Muse Glimmer 1.5 30B 稠密模型（`Q8_0` · `llama.cpp`）

面向 [AtomicChat Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF)（**Q8_0** 目标权重 + 融合 **Q8_0** 256K KV，可扩展至 384K–512K GPU 视觉 / 896K–1M CPU 视觉）、固定 **TP2** 共享输出头 **Q8_0 DFlash2-7**、固定 **PP2** 层切分 **4.2 MP** GPU 视觉（`64–4096` 视觉 token）、可选 `PARALLEL=2` 统一 KV 并发与上游 `--cache-disk` 跨重启 SSD 前缀缓存。

| 路线 | GPU / 拓扑 | 并发 | 32K 代码 | 128K 代码 | 32K 文章 | 128K 文章 | 峰值显存 / 内存 | 详细指南 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp`** | 双卡 2080 Ti 22 GiB，NVLink TP2（`U1024/B2048/D64`、GQA-16 融合 Q8 FA、TP2 DFlash2、PP2 GPU 视觉、`--cache-disk`） | 1–2 并发（`PARALLEL`） | **1,344.6 / 73.12** | **1,143.5 / 66.13** | **1,345.6 / 50.80** | **1,142.9 / 45.67** | 20.34 / 20.55 GiB · ≥32 GiB 内存 | [README](routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/README.zh-CN.md) |

### Qwen3.8-27B 稠密模型（`Q8_0` · `llama.cpp`）

面向 [OrcaRouter Qwen3.8-27B-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored-GGUF)（**Q8_0** 目标权重 + **Q8_0** 256K KV）、共享目标输出头的原版 [Inco Qwen3.8-27B-DFlash2 GGUF](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF)（**Q8_0**、3 个候选）、GPU 视觉（64–4096 视觉 token）与 GPU/RAM/SSD 自动分级持久化前缀缓存。

| 路线 | GPU / 拓扑 | 并发 | 32K 代码 | 128K 代码 | 32K 文章 | 128K 文章 | 峰值显存 / 内存 | 详细指南 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`qwen3.8-27b-sm75-2gpu-tp2-llamacpp`** | 双卡 2080 Ti 22 GiB，NVLink TP2（`U1024/B2048/D64`、GPU 视觉、SSD 前缀缓存） | 单请求 | **1,148.1 / 73.3** | **793.9 / 63.2** | **1,144.9 / 55.4** | **793.2 / 49.8** | 总计 41.3 GiB · ≥14 GiB 内存 | [README](routes/qwen3.8-27b-sm75-2gpu-tp2-llamacpp/README.zh-CN.md) |

单元格为 **预填充 / 解码 token/s**，条件为 **32,768 或 131,072 冷输入 token + 1,024 自然输出 token**（贪心采样、正常 EOS、无前缀复用、不计加载与预热）。完整基线对比、SSD 恢复延迟与验证详情见各路线 README。

## 引擎与补丁栈

| 引擎 | 上游锁定版本 | 补丁系列 | 构建产物 |
| --- | --- | --- | --- |
| **Strata**（`engines/strata/`） | [`3c18849d`](https://github.com/Niko1221/Strata/tree/3c18849d1ec6a9d737c05a691b0f339f502da6e5)（引擎 `0.1.78`） | [9 个模块化补丁](engines/strata/patches/README.md)：NVLink TP2、SM75 CUDA/HC 内核、v2 多卡持久化、自动前缀、EPYC/NPS4 布局与生命周期、多副本 NUMA 共享 arena、`--kv-grow` 保护、Qwen4 `q4_lite` 与 SM75 Q8_0 | `build/strata/sm75/strata`、`build/strata/sm75-q4lite/strata`、`build/strata/vision-sm75/bin/strata-vision` |
| **llama.cpp**（`engines/llama-cpp/`） | [`5aeac37a`](https://github.com/ggml-org/llama.cpp/tree/5aeac37a35b44fde4bdffaec9159f2fcb253b622)（Qwen3.8-27B）· [`38eff1303`](https://github.com/ggml-org/llama.cpp/tree/38eff1303a14f3a2e8fd0f8a3258622b5d633299)（Muse Glimmer 1.5） | [7 个补丁（`5aeac37a`）](engines/llama-cpp/patches/README.md) · [7 个补丁（`38eff1303`）](engines/llama-cpp/patches-38eff1303/README.md)：SM75 Q8/GQA-16 注意力、泛化 18 量化类型 SM75 MMVQ/MMQ 阈值表（`auto`）、TP2 共享头 DFlash2 与共享 NCCL 通信、PP2 多卡 `libmtmd` 视觉、SWA 预填充跳过、推测边界修正、懒初始化通信、SSD 持久化前缀缓存 | `build/llama-cpp/sm75-q8-persist/bin/llama-server`、`build/llama-cpp/sm75-muse-glimmer/bin/llama-server` |

## 假定环境

| 项目 | 参考配置 |
| --- | --- |
| GPU | **22 GiB** RTX 2080 Ti（SM75）；`*-2gpu-tp2-*` 与 `*-dp-tp2-*` 需要 **NVLink**（`NV2`），`1gpu`、`dp-1gpu` 与层切分备选无需 NVLink。普通 11 GiB 2080 Ti 未经验证。 |
| 内存 | **Qwen3.8-27B（`llama.cpp`）**：可用 ≥**14 GiB**；**Muse Glimmer 1.5 30B（`llama.cpp`）**：可用 ≥**32 GiB**（含 8 GiB `--cache-ram` 时约 38 GiB）；**Qwen4-35B-A3B（`Strata`）**：峰值约 54–57 GiB（**64 GiB 内存**可用，`dp-1gpu` 需 `/dev/shm` ≥40 GiB）；**Qwen3.8-Flash-Next（`Strata`）**：峰值约 103–113 GiB（建议 ≥128 GiB 内存，`dp-*` 需 `/dev/shm` ≥85 GiB）。 |
| 系统与工具链 | Linux x86-64，CUDA **13.4**、GCC **15.2**、CMake **4.2+**、Ninja、OpenSSL 开发包（`libssl-dev`）、Python **3.10+**、NCCL **2.29.7**（可由 `.venv` wheel 或系统 NCCL 提供）。 |

## 部署

### 1. 安装依赖、克隆仓库并拉取锁定源码

```bash
sudo apt-get update
sudo apt-get install -y build-essential git cmake ninja-build python3 python3-venv pkg-config libssl-dev

git clone https://github.com/airium/local-llm-airified.git
cd local-llm-airified

# 拉取全部引擎，或仅拉取所需引擎（--engine strata | --engine llama-cpp）：
python3 tools/setup_sources.py --engine all
```

若要复用本地已有克隆作为 detached worktree，请见 [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#repository-model)。

### 2. 创建统一 Python 环境（无需 PyTorch）

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

该轻量 `.venv` 同时满足两个引擎（含 `huggingface_hub` 与供 `llama.cpp` TP2 使用的 `nvidia-nccl-cu13==2.29.7` 头文件和动态库）。

### 3. 构建引擎

可按路线只构建所需引擎，也可一次性全部构建：

```bash
# 按指定路线构建：
bash build.sh --route qwen4-35b-sm75-2gpu-tp2-strata
bash build.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp
bash build.sh --route qwen3.8-27b-sm75-2gpu-tp2-llamacpp

# 或按引擎构建：
bash build.sh --engine strata --geometry all --vision
bash build.sh --engine llama-cpp
bash build.sh --engine all --geometry all --vision
```

默认值：`CUDA_TOOLKIT=/usr/local/cuda-13.4`（Strata）/ `/usr/local/cuda`（llama.cpp）、`BUILD_JOBS=16`。目录移动后会自动刷新过期的 CMake 路径；移动仓库后请重建 `.venv`。

### 4. 下载权重与准备 Pack

各路线的权重下载命令（以及 Strata 路线所需的 `iq_pack.py` / `qwen4_split_gguf.py` / `dflash2_pack.py` 步骤）见 [`routes/`](routes/) 下对应 README。

## 启动器与配置

运行 `bash launcher.sh` 进入跨引擎/全路线交互菜单，或直接命令行启动：

```bash
bash launcher.sh                                                          # 交互式 TUI（--plain 文本回退）
bash launcher.sh --list                                                   # 列出全部路线、引擎与构建状态
bash launcher.sh --route qwen4-35b-sm75-2gpu-tp2-strata --print-config
bash launcher.sh --route qwen4-35b-sm75-2gpu-tp2-strata --gpu 0,1         # Strata Qwen4-35B TP2
bash launcher.sh --route qwen3.8fn-sm75-2gpu-tp2-strata --gpu 0,1               # Strata Flash-Next TP2
bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp --gpu 2,3  # llama.cpp Muse Glimmer 1.5 TP2
bash launcher.sh --route qwen3.8-27b-sm75-2gpu-tp2-llamacpp --gpu 2,3           # llama.cpp Qwen3.8-27B TP2
```

每条路线也可独立运行 `bash routes/<route-id>/serve.sh`。**请以普通用户运行，不要使用 `sudo`。**

### 按路线独立的 `config.env` 与模型切换

每条路线支持独立的、Git 忽略的 `routes/<route-id>/config.env`，可由详细注释的 `routes/<route-id>/config.env.example` 复制而来（未注释项与内置默认值完全一致，并附有各已验证模型/量化变体的注释块，便于取消注释直接切换）。所有引擎遵循统一优先级：

1. **内置配置档默认值**（继承 `engines/<engine>/presets/` 下的共享 JSON 预设）
2. **各路线 `routes/<route-id>/config.env`**（或 `CONFIG_FILE`；Git 同时忽略 `config.env` 与 `routes/*/config.*.env`）
3. **调用方环境变量**（与 `config.env` 键名完全一致，如 `TARGET_MODEL`、`VISION_MODEL`、`DRAFT_MODEL`、`MAX_CONTEXT`、`PARALLEL`、`VRAM_RESERVE_MIB`）
4. **核心通用 CLI 参数**（`--profile`、`--gpu`、`--port`、`--host`、`--vision`、`--print-config`）

无需修改 `config.env` 即可快速切换模型或量化版本：

- **一次性环境变量覆盖**（相对子路径自动在 `MODEL_ROOT` 下解析）：
  ```bash
  TARGET_MODEL=unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-Q8_0.gguf \
  VISION_MODEL=unsloth/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  DRAFT_MODEL=unsloth/Muse-Glimmer-1.5-30B-GGUF/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp
  ```
- **可复用同级 `CONFIG_FILE`**（创建 Git 忽略的 `routes/<route-id>/config.<variant>.env`，首行 `source "${ROUTE_DIR}/config.env"` 后仅写模型覆盖项）：
  ```bash
  CONFIG_FILE=config.atomic.env bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp
  ```
  `CONFIG_FILE` 裸文件名仅在路线目录内解析，文件不存在时停止启动。使用 `CONFIG_FILE=/dev/null` 可跳过本地配置。调用方环境变量仍优先。

## 共享能力

- **启动前 GPU 占用保护（`GPU_PREFLIGHT=auto`）：** 启动前通过 `nvidia-smi`（显存占用 + `pmon` 计算/图形进程）检查全部目标 GPU；若占用超过 `GPU_BUSY_ABORT_MIB`（默认 `1536 MiB`），在加载权重前中止并输出 GPU 编号与占用进程。在 Strata 路线上（`VRAM_RESERVE_MIB=auto`），独享空闲显卡（`≤64 MiB` 且 0 进程）自动向引擎传入 `--vram-reserve-mib 256`，轻度桌面占用保留 `700 MiB`。设 `GPU_PREFLIGHT=off` 可跳过。
- **轻量 GGUF 头文件预检（`tools/gguf_preflight.py`）：** llama.cpp 启动前仅解析 GGUF 头部（不校验权重数据），提前拦截架构不匹配、分片缺失或编号错误与目标/视觉/草稿文件错配，并对 SM75 非原生 `BF16`/`NVFP4` 张量输出非致命提示。
- **按模型校验的 `MAX_CONTEXT` 覆盖：** 默认保持 `262144`（256K），按模型原生上下文上限做防御性校验（Flash-Next 与 Qwen3.8-27B 最高 `262144`，Qwen4-35B-A3B 与 Muse Glimmer 1.5 30B 最高 `1048576`）。
- **自动持久化前缀缓存：** Strata（`v2` 原生会话，默认 `../strata-kv-caches`）与 `llama.cpp`（去重 SSD 分块，默认 `../llama-cpp-kv-caches/prefix-v1` 或 `muse-glimmer-1.5`）均按模型/视觉/草稿标识隔离缓存，同一缓存目录下切换模型完全安全。
- **统一视觉开关（`--vision off|cpu|gpu`）：** 在 Strata（`strata-vision`）与 `llama.cpp`（`--mmproj`）上均使用相同参数切换。
- **EPYC/NPS4 CPU 布局（Strata）：** 检测到符合条件的单路四节点 EPYC 拓扑时自动启用分节点专家放置与专属 PID `numad` 租约（`CPU_NUMA_POLICY=auto`，设 `off` 可关闭）。

## 故障排查

- **不要使用 `sudo`：** 以 root 运行会留下 root 属主的缓存与租约文件，导致普通用户后续无法复用或清理。
- **GPU 忙碌预检中止：** 释放占用 GPU、改用其他 `--gpu` 编号，或设 `GPU_PREFLIGHT=off`。
- **缺少 `libnccl.so.2`（`llama.cpp`）：** 确认 `.venv` 已安装 `requirements.txt` 中的 `nvidia-nccl-cu13==2.29.7`，或导出指向系统 NCCL 的 `NCCL_ROOT`。
- **EPYC `numad` 权限报错（Strata）：** 设 `CPU_NUMA_POLICY=off` 或允许免密 `sudo -n` 调用 `numad` 客户端。

## 开发

多引擎补丁流程、新增路线、实验工作树、测试与诊断见 [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)。

## 上游与模型署名

封装代码与补丁：[MIT](LICENSE)。上游 [Strata](https://github.com/Niko1221/Strata)（MIT）与 [llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT）各自保留 `vendor/` 下的原始许可证。权重与草稿模型请从 AtomicChat、OrcaRouter、Unsloth、RadixArk 与 Inco 单独下载，许可以对应模型页为准。
