# Airified Strata

[English](README.md) · [简体中文](README.zh-CN.md)

基于 [Strata](https://github.com/Niko1221/Strata) 的 Turing（`SM75`）本地 MoE 推理部署套件（支持 **Qwen3.8-Flash-Next** `Q4_K_M` 与 **Qwen4-35B-A3B** `Q8_0`），提供内存专家卸载、针对 SM75 的 CUDA 内核优化、双卡 NVLink 张量并行（`--tp 2`）、四节点 NUMA 共享内存多副本数据并行（`DP=N`、`DP=N/2 × TP=2`）、VMM 弹性 KV↔专家显存共享（`--kv-grow`）以及可跨重启的自动 `v2` 前缀复用。

仓库根目录共享一份固定版本的引擎与补丁栈（`upstream.json`、`patches/`、`build.sh --geometry flash_next|q4_lite|all`），各模型与并行拓扑方案独立存放在 [`routes/`](routes/) 下，并通过交互式入口 [`launcher.sh`](launcher.sh) 统一选择和启动。

[路线与性能](#路线与性能) · [部署](#部署) · [启动器与配置](#启动器与配置) · [共享能力](#共享能力) · [故障排查](#故障排查)

## 路线与性能

所有路线均面向 **22 GiB RTX 2080 Ti（SM75）**、262,144 单元 INT8 KV、DFlash2 推测解码与 CPU 内存专家卸载（其中 `qwen4-35b-sm75-2gpu-tp2` 实现 100% 专家显存驻留）。

### Qwen4-35B-A3B（`Q8_0`，`q4_lite` 几何构建）

面向 [Unsloth Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)（**Q8_0**，经 `qwen4_split_gguf.py` 切出 40 层主干 + 分片 2 PLE）及 **RadixArk DFlash2 `q4_0-selq4`**（`213 MiB`、`--spec 6`、`--draft-conf 0.35`；Inco `q4_0-selq4` 在 `0.45` 下追平）。**64 GiB 内存**主机即可流畅运行（峰值内存约 54–57 GiB，零 swap）。

#### 单请求路线（1–2 张 GPU）

| 路线 | GPU / 拓扑 | 并发 | 32K 代码 | 128K 代码 | 32K 文章 | 128K 文章 | 峰值显存 / 内存 | 详细指南 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`qwen4-35b-sm75-2gpu-tp2`** | 双卡 2080 Ti 22 GiB，NVLink `--tp 2`（100% 驻留 `5,120+5,120` 专家，零 doorbell） | 单请求 | **5,805.4 / 223.12** | **5,581.2 / 208.86** | **5,715.3 / 170.64** | **5,549.0 / 170.67** | 20.37 / 19.81 GiB · ~55.4 GiB | [README](routes/qwen4-35b-sm75-2gpu-tp2/README.zh-CN.md) |
| **`qwen4-35b-sm75-1gpu`** | 单卡 2080 Ti 22 GiB，独立运行（`--prefill 32768`、`--kv-grow`、`STRATA_DF2_HEAD=native`、5,362 槽位） | 单请求 | **3,544.7 / 177.30** | **3,336.1 / 156.86** | **3,412.7 / 129.46** | **3,320.1 / 125.77** | 20.81 GiB · ~54.2 GiB | [README](routes/qwen4-35b-sm75-1gpu/README.zh-CN.md) |

#### 多副本并发路线（2+ 张 GPU，共享四节点 NUMA 内存 arena）

| 路线 | GPU / 拓扑 | 并发 | C=1 32K · 128K 代码（PP / TG） | C=2 32K 代码 · 文章（聚合 PP / 聚合 TG） | C=2 128K 代码 · 文章（聚合 PP / 聚合 TG） | 峰值显存 / 内存（`/dev/shm`） | 详细指南 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| **`qwen4-35b-sm75-dp-1gpu`** *（双卡，`DP=2`）* | 2+ × 2080 Ti 22 GiB，`DP=N`（按 `--gpu` 自动扩展，无需 NVLink，32K，`--kv-grow`，原生 DF2 头） | **N 并发** | **3,485 / 156.8** · **3,291 / 164.5** | **6,671 / 348.0** · **6,801 / 254.4** | **6,524 / 341.2** · **6,516 / 232.9** | 20.81 GiB/卡 · ~57.2 GiB（`34.4 GiB`） | [README](routes/qwen4-35b-sm75-dp-1gpu/README.zh-CN.md) |

在与 `dp-1gpu` 相同的 `/v1/chat/completions` 流式 C=1 口径下，独立 `qwen4-35b-sm75-2gpu-tp2` 实测 **5,660 / 213.7**（32K 代码）、**5,574 / 218.2**（128K 代码）、**5,573 / 170.3**（32K 文章）、**5,521 / 162.8**（128K 文章）；独立 `qwen4-35b-sm75-1gpu` 实测 **3,510 / 161.3**（32K 代码）、**3,300 / 162.5**（128K 代码）、**3,381 / 123.7**（32K 文章）、**3,300 / 122.5**（128K 文章）——与 `qwen4-35b-sm75-dp-1gpu` C=1 误差约 1–2%，并在 C=2 时实现近 **2.0×** 线性扩展（32K / 128K 代码波耗时 `15.8 s` / `46.4 s`）。在 `STRATA_FOLLOW_DIR` 同轨迹重放中，校准后的 DFlash2 `q4_0-selq4`（RadixArk / Inco / Unsloth GGUF 均达 **193.4–193.9 tok/s**）较无推测解码（`117.8 tok/s`）提速 **+64%**，较原生 MTP（`169.9 tok/s`）快 **+14%**。

### Qwen3.8-Flash-Next（`Q4_K_M`，`flash_next` 几何构建）

面向 [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF)（**Q4_K_M**、262,144 单元 INT8 KV、Strata **DFlash2** 草稿包 0.5 置信度）。

#### 单请求路线（1–2 张 GPU）

| 路线 | GPU / 拓扑 | 并发 | 32K 代码 | 128K 代码 | 32K 文章 | 128K 文章 | 峰值显存 / 内存 | 详细指南 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`qwen3.8fn-sm75-2gpu-tp2`** *（默认）* | 双卡 2080 Ti 22 GiB，NVLink `--tp 2` *（含层切分备选）* | 单请求 | **3333 / 121.25** | **3288 / 122.80** | **3412 / 106.34** | **3302 / 102.74** | 20.86 / 20.91 GiB · ~113 GiB | [README](routes/qwen3.8fn-sm75-2gpu-tp2/README.zh-CN.md) |
| **`qwen3.8fn-sm75-1gpu`** | 单卡 2080 Ti 22 GiB，独立运行（`--prefill 32768`、`--kv-grow`） | 单请求 | **1958 / 102.34** | **1926 / 102.53** | **2041 / 81.03** | **1934 / 78.98** | 20.89 GiB · ~102 GiB | [README](routes/qwen3.8fn-sm75-1gpu/README.zh-CN.md) |

#### 多副本并发路线（2+ 张 GPU，共享四节点 NUMA 内存 arena）

| 路线 | GPU / 拓扑 | 并发 | C=1 32K 代码（PP / TG） | C=2 32K · 128K（总 PP / 总 TG） | C=4 32K · 128K（耗时 · 总 PP · TG） | 峰值显存 / 内存 | 详细指南 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| **`qwen3.8fn-sm75-dp-1gpu`** *（4 卡，`DP=4`）* | 2+ × 2080 Ti 22 GiB，`DP=N`（按 `--gpu` 自动决定副本数，无需 NVLink，32K，`--kv-grow`） | **N 并发** | **1697.8 / 99.2** | **3428 / 173.9** · **3673 / 167.2** | **34.5 s**（6671 · **310.0**）· **87.6 s**（7171 · **296.0**） | 20.89 GiB/卡 · ~112 GiB | [README](routes/qwen3.8fn-sm75-dp-1gpu/README.zh-CN.md) |
| *`qwen3.8fn-sm75-dp-1gpu`（2 卡，`--gpu 3,2`）* | *双卡 2080 Ti 22 GiB，`DP=2`（同一路线）* | *2 并发* | *1701.6 / 100.9* | ***3405 / 175.3** · **3692 / 169.9*** | *62.8 s（2654 · 87.5×2）· 169.9 s（3349 · 85.8×2）* | *20.89 GiB/卡 · ~103 GiB* | [README](routes/qwen3.8fn-sm75-dp-1gpu/README.zh-CN.md) |
| **`qwen3.8fn-sm75-dp-tp2`** *（4 卡，`DP=2 × TP=2`）* | 4+（偶数）× 2080 Ti 22 GiB，`DP=N/2 × TP=2`（NVLink 配对，16K 预填充） | **N/2 并发** | **3288.9 / 127.7** | **6327 / 236.3** · **6425 / 227.4** | **40.2 s**（4240 · 109.8×2）· **101.6 s**（5618 · 109.6×2） | 20.91 GiB/卡 · ~104 GiB | [README](routes/qwen3.8fn-sm75-dp-tp2/README.zh-CN.md) |

对于任意 `N ≥ 2` 张卡（`--gpu 0,1` 即 `DP=2`，`--gpu 0,1,3` 即 `DP=3`，`--gpu 0,1,2,3` 即 `DP=4`），若需最大并发数或无 NVLink，优先选择 **`dp-1gpu`**；若具备多组 NVLink 且看重 1–2 路并发的最低单请求延迟，优先选择 **`dp-tp2`**。

单元格为 **预填充 / 解码 token/s**，条件为 **32768 或 131072 冷输入 token + 1024 个自然输出 token**（贪心采样、正常 EOS、无前缀复用、不计模型加载和预热）。两条单请求路线均为空闲主机下精确 `32,768` / `131,072` 原始 token 样本的两次全新进程均值；多副本并发测试采用 `/v1/chat/completions` 流式接口（聊天模板额外增加约 24 token，使 `32,792` token 跨过 32K 分块边界拆成两块 `16.4K`）。在完全相同的 `/v1/chat/completions` C=1 口径下，单卡 `1gpu`（32K 代码 **1683 / 96.7**、文章 **1684 / 77.9**、128K 代码 **1836 / 102.4**）与 `dp-1gpu` C=1（**1698–1702 / 99.2–100.9**、**1726–1743 / 78.7–80.5**）一致，双卡 `2gpu-tp2`（**3291 / 125.3**、**3224 / 96.3**）与 `dp-tp2` C=1（**3289 / 127.7**、**3258 / 100.1**）一致。多副本表中 `总 PP` 为整波输入 token 数 / TTFT 跨度，`总 TG` 为并发流式解码速率之和（`109.8×2` / `87.5×2` 表示 `DP=2` 每波 2 路在途）。Strata 的 C++ 引擎版本号（`0.1.x`）与 GitHub 发布标签（`v0.2.x`）分开编号：[上游 `3c18849d`](https://github.com/Niko1221/Strata/tree/3c18849d1ec6a9d737c05a691b0f339f502da6e5) 位于 [`v0.2.29`](https://github.com/Niko1221/Strata/releases/tag/v0.2.29) 之后 62 个提交，引擎版本为 `0.1.78`。完整基线对比、缓存命中率与验证记录见各路线 README。

## 假定环境

| 项目 | 参考配置 |
| --- | --- |
| GPU | **22 GiB** RTX 2080 Ti（SM75）；`2gpu-tp2` 与 `dp-tp2` 需要 **NVLink**（`NV2`），`dp-1gpu`、`1gpu` 与层切分备选无需 NVLink |
| PCIe | 每张显卡需完整 **PCIe 3.0 x16** 链路；专家经由 PCIe 从内存读取，更窄链路会显著降速 |
| CPU | AMD EPYC 7B13，单路，**NPS4**；其他 x86-64 CPU 可用，但不启用[自动 EPYC/NPS4 布局](#自动-epycnps4-cpu-布局) |
| 内存 | 参考主机 **256 GiB** DDR4-3200；**Qwen4-35B-A3B `Q8_0`** 峰值约 **54–57 GiB**（**64 GiB 内存**主机可用；`dp-1gpu` 需 `/dev/shm` 至少余 **40 GiB**）；**Qwen3.8-Flash-Next `Q4_K_M`** 峰值约 **103–113 GiB**（`dp-*` 需 `/dev/shm` 至少余 **85 GiB**） |
| 存储 | **Qwen4-35B-A3B `Q8_0`**：分片与投影器约 **57 GB** + 40 层主干视图约 36 GB + pack/草稿包约 1 GB；**Qwen3.8-Flash-Next `Q4_K_M`**：分片与投影器约 **120 GB** + pack 1.5 GB；另加持久前缀预算（默认 64 GiB） |
| 系统与工具链 | Linux x86-64（Ubuntu 26.04.1 LTS，NVIDIA 驱动 615.71.09），CUDA **13.4**、GCC **15.2**、CMake **4.2.3**、Ninja、Python **3.10+** |
| Strata 基线 | [`3c18849d`](https://github.com/Niko1221/Strata/tree/3c18849d1ec6a9d737c05a691b0f339f502da6e5)（引擎 `0.1.78`，`v0.2.29` 之后 62 个提交）加 [9 个模块化本地补丁](upstream.json)；ggml 与视觉塔均内置于 Strata |

**普通 11 GiB 的 2080 Ti 未经验证。** 构建目标为 `75-real`；低于 64 GiB（Qwen4-35B）或 128 GiB（Qwen3.8-Flash-Next）的内存未测试。

## 功能与优化

所有路线共享根目录补丁系列（详见 [patches/README.md](patches/README.md)）：

| 改动 | 收益 |
| --- | --- |
| [NVLink TP2 引擎](patches/nvlink-tp2-engine.patch) | 可捕获进 CUDA Graph 的自定义 P2P NVLink all-reduce/reduce-scatter（`--tp 2`）、48 层序列并行超连接、融合 combine+exchange+write、并行 H2D 借用回填、均衡 top-10,090 专家切分及双卡切分 Q6_K 输出头（`STRATA_PEER_HEAD_SPLIT=1`）。 |
| [SM75 CUDA 与原生 HC 内核](patches/sm75-cuda-and-hc-native-kernels.patch) | Turing BF16→FP16 张量核心投影、Q5_0 分组/融合专家、双瓦片 SM75 GDN TC 递推、6-token 混合原生 Q4_K/Q6_K/Q5_0 超连接读取（`STRATA_HC_NATIVE=1`、`STRATA_HC_NATIVE_NO_BF16=1`）及 SM75 启动融合。 |
| [多卡会话持久化](patches/multi-rank-session-persistence.patch) | 支持双卡 TP2（`tp2:0:48,0:48`）、层切分阶段与单卡（`0:48`）的 `v2` 原生 `SAVE`/`RESTORE`、DFlash2 环日志持久化、无竞争 TP2 块同步检查点、规范化索引器备用行导出及 `STRATA_SESSION_VERIFY=1`。 |
| [自动持久前缀](patches/automatic-persistent-prefix-cache.patch) | 原子化、文件锁保护的跨重启前缀复用，支持 16K 分支检查点、LRU 淘汰、EOS 安全的 `DONE` 后收尾及有界图像线缆键。 |
| [EPYC/NPS4 专家布局](patches/nps4-expert-row-placement.patch)、[服务生命周期](patches/epyc-nps4-service-lifecycle.patch) | 四节点 NUMA 专家行放置（4 KiB 页）与 CPU 线程绑定，带 cgroup 边界检查和专属 PID 的 `numad` 租约。 |
| [多副本 NUMA 共享 arena](patches/multi-replica-numa-shared-arena.patch) | 100% 四节点 NUMA 放置的 `/dev/shm` 共享专家 arena（修复并行 `posix_fallocate` 与 `cudaHostRegister` 启动竞态）、跨四节点条带化副本线程池与数字 `--host-core`，以及冷提示均衡路由（`DP=4` 解码提升 2.2 倍、`DP=2 × TP=2` 突发耗时缩短 34%）。 |
| [CUDA `--kv-grow` 显存评估保护](patches/cuda-kv-grow-vram-fit-guard.patch) | 修正 `vram_fit.py` 在 CUDA/HIP 上误将借用的 `--prefill 32768` 计入额外显存以及在 `--kv-grow` 时注入 `--kv-resident 4096` 的问题，启用 VMM 动态 KV↔专家共享（Flash-Next 在 ≤16K 驻留 `4,981` 槽位，Qwen4-35B 驻留 `5,362` 槽位；`DP=4` C=4 32K 解码再增 +11.5%）。 |
| [Qwen4-35B `q4_lite` 与 SM75 Q8_0 优化栈](patches/qwen4-35b-q4lite-and-sm75-q8.patch) | 多几何 `q4_lite` 引擎构建（`build.sh --geometry q4_lite|all`）、零不均衡全显存驻留 TP2 Q8_0 快路径（零 doorbell、`5,120+5,120` 专家）、Turing `m8n8k16` INT8 TC 超连接（`STRATA_HC_Q8_TC=1`）、原地打包 Q8_0 + `T≥2` INT8 TC 稠密投影（`STRATA_Q8_INPLACE=1`）、TP2 MTP `Prefill::draft_kv` NaN 修复及 `Dflash2Drafter::bind` 切分头安全保护。 |

其中若干 SM75 算子是配置文件显式启用的改变舍入路径；整体请求输出与上游并非逐位一致。

## 部署

以下准备与构建步骤只需执行**一次**，`routes/` 下所有路线共享。

### 1. 安装依赖并克隆

安装 CUDA 13.4 和兼容驱动（[NVIDIA 指南](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)），然后：

```bash
sudo apt-get update
sudo apt-get install -y build-essential git cmake ninja-build python3 python3-venv pkg-config

git clone https://github.com/airium/strata-airified.git
cd strata-airified
python3 tools/setup_sources.py
```

此命令只获取 `upstream.json` 固定的 Strata 版本，不下载提交历史。若需复用本地 Strata 克隆作为工作树基础，请见 [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#repository-model)。

### 2. 创建 Python 环境

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r vendor/strata/terminal/requirements.txt 'huggingface_hub[cli]'
```

### 3. 下载模型、投影器和草稿包

下载到同级的 `models/` 目录。如有需要，先运行 `.venv/bin/hf auth login`。

#### 选项 A：Qwen3.8-Flash-Next（`Q4_K_M`，约 120 GB）

```bash
MODEL_ROOT="$(pwd)/../models"
.venv/bin/hf download orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF \
  Qwen3.8-Flash-Next-Uncensored-Q4_K_M-00001-of-00003.gguf \
  Qwen3.8-Flash-Next-Uncensored-Q4_K_M-00002-of-00003.gguf \
  Qwen3.8-Flash-Next-Uncensored-Q4_K_M-00003-of-00003.gguf \
  mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf \
  --local-dir "$MODEL_ROOT/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF"

mkdir -p runtime/dflash2
curl -L -o runtime/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack \
  https://github.com/Niko1221/Strata/releases/download/v0.2.12/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack
echo '4df2e5ab2b47c064afbe662e16e4f06569877125c2d0e2123a4ac755266c664c  runtime/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack' | sha256sum -c
```

#### 选项 B：Qwen4-35B-A3B（`Q8_0`，约 57 GB）

```bash
MODEL_ROOT="$(pwd)/../models"
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf \
  mmproj-F16.gguf \
  --local-dir "$MODEL_ROOT/unsloth/Qwen4-35B-A3B-GGUF"

.venv/bin/hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  model.safetensors config.json \
  --local-dir "$MODEL_ROOT/RadixArk/Qwen4-35B-A3B-Dflash2"
```

*（亦可使用 `incoai/Qwen4-35B-A3B-DFlash2`，以相同方式打包并在 `--draft-conf 0.45` 下与 RadixArk 持平。）*

### 4. 构建共享引擎与图像读取器

```bash
bash build.sh --geometry all        # 同时构建 build/sm75/strata（flash_next）与 build/sm75-q4lite/strata（q4_lite）
# 或仅构建单个几何：
#   bash build.sh --geometry flash_next
#   bash build.sh --geometry q4_lite
bash build-vision.sh                # 图像读取器 -> build/vision-sm75/bin/strata-vision
```

默认值：`CUDA_TOOLKIT=/usr/local/cuda-13.4`、`BUILD_JOBS=16`（读取器为 8）。目录移动后会自动刷新过期的 CMake 路径；移动仓库后请重建 `.venv`。

### 5. 生成兼容 pack

#### Qwen3.8-Flash-Next（`Q4_K_M`，约 1.5 GB，不复制专家权重）

```bash
.venv/bin/python vendor/strata/terminal/tools/iq_pack.py \
  --gguf "$MODEL_ROOT/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF/Qwen3.8-Flash-Next-Uncensored-Q4_K_M-00001-of-00003.gguf" \
  --out runtime/packs/orca-q4_k_m --compat-bf16
```

#### Qwen4-35B-A3B（`Q8_0`：逐字节 40 层主干切分 + 约 741 MB pack + 213 MB DFlash2 草稿包）

```bash
mkdir -p runtime/models runtime/packs runtime/dflash2

# 1. 从 Unsloth 分片 1 切出逐字节 40 层主干 GGUF（零重新量化）：
.venv/bin/python vendor/strata/terminal/tools/qwen4_split_gguf.py \
  --gguf "$MODEL_ROOT/unsloth/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" \
  --out runtime/models/qwen4-35b-a3b-q8_0-trunk40.gguf

# 2. 生成兼容 pack：
.venv/bin/python vendor/strata/terminal/tools/iq_pack.py \
  --gguf runtime/models/qwen4-35b-a3b-q8_0-trunk40.gguf \
  --out runtime/packs/qwen4-35b-q8_0 --compat-bf16

# 3. 打包 RadixArk DFlash2 草稿模型（Q4_0 权重 + Q4_0 选择器 = 213 MiB）：
.venv/bin/python vendor/strata/terminal/tools/dflash2_pack.py \
  "$MODEL_ROOT/RadixArk/Qwen4-35B-A3B-Dflash2/model.safetensors" \
  "$MODEL_ROOT/RadixArk/Qwen4-35B-A3B-Dflash2/config.json" \
  runtime/dflash2/qwen4-35b-a3b-radixark-dflash2.q4_0-selq4.pack \
  --q4_0 --q4_0-selector
```

## 启动器与配置

### 交互式菜单与 CLI（`launcher.sh`）

在终端运行 `bash launcher.sh` 可通过交互界面选择路线与配置文件、临时覆盖 `GPU_DEVICES` / `PORT` / `VISION_MODE`、预览解析后的 JSON 或执行构建：

```bash
bash launcher.sh                                              # 交互式 TUI 菜单（纯文本回退：--plain）
bash launcher.sh --list                                       # 列出全部路线、配置与构建状态
bash launcher.sh --route qwen3.8fn-sm75-2gpu-tp2 --print-config
bash launcher.sh --route qwen3.8fn-sm75-2gpu-tp2 --gpu 0,1    # CLI 直接启动
bash launcher.sh --route qwen3.8fn-sm75-1gpu --gpu 2 --port 3894
bash launcher.sh --route qwen3.8fn-sm75-dp-1gpu --gpu 0,1 --port 3895         # DP=2（任意 N >= 2 张卡）
bash launcher.sh --route qwen3.8fn-sm75-dp-1gpu --gpu 0,1,3 --port 3895       # DP=3（保留 GPU 2 空闲）
bash launcher.sh --route qwen3.8fn-sm75-dp-1gpu --gpu 0,1,2,3 --port 3895     # DP=4
bash launcher.sh --route qwen3.8fn-sm75-dp-tp2 --gpu 0,1,2,3 --port 3896      # DP=2 x TP=2（任意偶数 N >= 4）
bash launcher.sh --route qwen4-35b-sm75-2gpu-tp2 --gpu 2,3 --port 3893        # Qwen4-35B Q8_0 NVLink TP2
bash launcher.sh --route qwen4-35b-sm75-1gpu --gpu 0 --port 3894              # Qwen4-35B Q8_0 单卡
bash launcher.sh --route qwen4-35b-sm75-dp-1gpu --gpu 2,3 --port 3895         # Qwen4-35B Q8_0 DP=N（任意 N >= 2）
```

每条路线也可直接独立运行自身的 `serve.sh`：

```bash
bash routes/qwen3.8fn-sm75-2gpu-tp2/serve.sh --vision cpu
bash routes/qwen3.8fn-sm75-1gpu/serve.sh --gpu 0 --port 3894
```

**请以普通用户运行，不要使用 `sudo`。**

### 按路线独立的 `config.env`

每条路线拥有各自独立、Git 忽略的 `routes/<route>/config.env`（同目录 `config.env.example` 与内置默认值完全一致），切换路线或同机并行多条路线时互不干扰：

1. **内置默认值：** 自动选用仓库内 `.venv/bin/python`、`runtime/packs/orca-q4_k_m`、`runtime/dflash2/…selq4.pack`、`runtime/routes/<route>/`、同级 `../models`、`../strata-kv-caches`、`HOST=127.0.0.1`、`PORT=3893`、`CPU_NUMA_POLICY=auto`、`VISION_MODE=off`，以及该路线的 `default_profile` 与 `default_gpu_devices`。
2. **各路线 `routes/<route>/config.env`**（可选，Git 忽略）：复制 `routes/<route>/config.env.example` 后按需修改 `GPU_DEVICES`、`PORT`、`HOST`、`VISION_MODE`、`SERVED_NAME`、`PERSISTENT_CACHE_DIR` 或 `STRATA_HOST_CORE` / `REPLICA_HOST_CORES`。
3. **环境变量与命令行参数**（`--profile`、`--gpu`、`--port`、`--host`、`--vision`、`--max-context`、`--vram-reserve-mib`）始终优先级最高。显式指定 `CONFIG_FILE=/path/to/file.env` 时仅加载该文件，便于隔离实验。

共享 pack 与草稿包默认位于仓库根目录 `runtime/`；各路线的解析配置、日志和 NUMA 租约默认隔离在 `runtime/routes/<route>/` 下（除非显式设置 `RUNTIME_DIR`）。

| 设置 | 默认值 / 用途 |
| --- | --- |
| `PROFILE` | 路线 `route.json` 中的 `default_profile` |
| `GPU_DEVICES` | 路线 `default_gpu_devices`（`2gpu-tp2` 为 `2,3`，`1gpu` 为 `0`，`dp-*` 路线为 `0,1,2,3` 且自动按卡数扩展副本数）；**请改为你的物理 GPU 编号** |
| `HOST` / `PORT` | `127.0.0.1` / `3893` |
| `SERVED_NAME` | `orcarouter-qwen3.8-flash-next-q4-k-m`（`flash_next`）/ `qwen4-35b-a3b-q8-0`（`q4_lite`） |
| `MAX_CONTEXT` | `262144`（默认 256K；256 的倍数，`flash_next` 范围 `4096..262144`，`q4_lite` 范围 `4096..1048576`；可用 `--max-context` 覆盖） |
| `VRAM_RESERVE_MIB` / `GPU_PREFLIGHT` | `auto` / `auto`：独享空闲 GPU（`≤64 MiB` 且 0 进程）→ `256 MiB`；轻度桌面进程 → `700 MiB`；超过 `1536 MiB`（`GPU_BUSY_ABORT_MIB`）→ 启动前中止。可显式指定 `≥100` 整数或 `GPU_PREFLIGHT=off` |
| `MODEL_ROOT` | 同级 `../models`；`TARGET_MODEL`、`PLE_GGUF` 与 `MMPROJ` 可单独覆盖 |
| `PACK_DIR` / `DRAFT_PACK` / `MTP_DIR` | 按几何自动指向 `runtime/packs/`、`runtime/dflash2/` 与 `runtime/mtp/` 下的默认路径 |
| `PYTHON_BIN` | 自动检测仓库内 `.venv/bin/python`，不存在时回退 `python3` |
| `CPU_NUMA_POLICY` | `auto`；`off` 关闭 EPYC/NPS4 布局 |
| `PERSISTENT_CACHE_DIR` / `_GIB` / `_MIN_TOKENS` | 同级 `../strata-kv-caches` / `64` / `1024` |
| `VISION_MODE` / `VISION_MAX_TOKENS` | `off`（可选 `off`、`cpu`、`gpu`；构建视觉读取器后建议设为 `cpu`）/ `auto`（CPU 1024，GPU 4096） |
| `STRATA_HOST_CORE` / `STRATA_POOL_CORES` | 可选的显式 CPU 核心绑定（同机并发运行多条路线时用于无重叠绑核） |
| `REPLICA_HOST_CORES` | 可选的 `dp-*` 路线每副本 `--host-core` 逗号列表（每副本一个核号，对齐本地 PCIe NUMA 节点） |

## 共享能力

### 持久前缀

`-persistent` 配置会在请求完成时保存原生 `v2` 会话快照，并在后续请求和重启后复用最长兼容前缀，仅预填充未缓存后缀；每 16K token 的周期检查点支持分支对话从较早边界续接。

- `PERSISTENT_CACHE_DIR` 在仓库外以私有权限创建（`prefixes/` 自动、`sessions/` 用于显式 `/slots/0`）。
- 构建、算子、模型、KV、上下文或 rank/层布局变化会隔离命名空间。
- `"cache_prompt": false` 跳过复用和保存；`"strata_checkpoint": false` 仅复用不保存。带图像请求跳过磁盘层（重复图像仍复用进程内缓存）。
- 复用应通过响应中的原生计数（`prompt_tokens_details.cached_tokens`）验证，而非仅看文件生成。

### 启动前 GPU 占用检查与自适应显存预留

默认启用 `VRAM_RESERVE_MIB=auto` 与 `GPU_PREFLIGHT=auto`（覆盖全部路线），启动前会通过 `nvidia-smi`（显存占用及 `pmon` 计算/图形进程）检查 `GPU_DEVICES`（以及 GPU 视觉模式下的 `VISION_CUDA_DEVICE`）中的每张目标显卡：

- **独享空闲显卡**（`0` 个外部进程且占用 `≤64 MiB`）：自动设为 `--vram-reserve-mib 256`（实测无头安全下限——TP2 副卡在 CUDA Graph 捕获与预填充阶段会比预留值多占约 40 MiB，设为 `256 MiB` 既可比默认 700 MiB 回收每卡 444 MiB，又稳定保留 ~215+ MiB 真实余量）。
- **轻度桌面/图形占用**（占用 `>64 MiB` 或存在 Xorg/GNOME 等进程且 `≤1536 MiB`）：保持 `--vram-reserve-mib 700` 以防桌面合成器突增显存引发异常。
- **重度占用显卡**（超过 `1536 MiB`，可通过 `GPU_BUSY_ABORT_MIB` 调整）：在加载权重前直接报错中止并列出占用 GPU 及进程信息；如需跳过请设 `GPU_PREFLIGHT=off`。

上下文长度默认保持 **`262144`（256K）**，可通过 `MAX_CONTEXT` 按需调整（受各模型原生 GGUF `context_length` 校验保护：Flash-Next 最高 `262144`，Qwen4-35B-A3B 最高 `1048576`）。磁盘持久前缀缓存会自动按上下文长度隔离命名空间。

### 图像输入

`VISION_MODE=cpu` 在 CPU 上运行 F16 投影器（`VISION_THREADS`，默认 16），不占用显存。`VISION_MODE=gpu` 在 `VISION_CUDA_DEVICE`（默认首张文本显卡）上编码并占用部分专家缓存显存。`VISION_MAX_TOKENS=auto` 在 CPU 上预算 1024、GPU 上 4096；单次启动可用 `--vision off|cpu|gpu` 覆盖。

### 自动 EPYC/NPS4 CPU 布局

`CPU_NUMA_POLICY=auto` 时，启动器会检查服务 cgroup 限制内是否为单路 AMD EPYC 四节点均衡拓扑及支持 NPS4 的构建，仅满足时启用分节点专家放置与绑核；其他拓扑保持默认路径（`--print-config` 的 `cpu_numa_policy` 显示结果）。若运行了 `numad`，仅通过 `sudo -n` 排除引擎 PID 并在退出时撤销；未配置免密 sudo 时请设 `CPU_NUMA_POLICY=off`。

### API

兼容 OpenAI 的端点（`/health`、`/v1/models`、`/v1/chat/completions`、`/slots`、`/metrics`）：

```bash
curl http://127.0.0.1:3893/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"orcarouter-qwen3.8-flash-next-q4-k-m","messages":[{"role":"user","content":"Explain binary search briefly."}],"max_tokens":256,"temperature":0}'
```

图像通过 `image_url` data URL 传入；`"reasoning_effort":"none"` 可按请求关闭思考。

## 故障排查

- **不要使用 `sudo`。** 服务任何部分都不需要 root；以 root 运行会留下 root 属主的缓存与租约文件，导致后续普通用户无法复用或清理。
- **内存不足：** **Qwen4-35B-A3B `Q8_0`** 约占 54–57 GiB 主机内存（64 GiB 内存主机可用，`dp-1gpu` 需 `/dev/shm` ≥40 GiB）；**Qwen3.8-Flash-Next `Q4_K_M`** 约占 75 GiB 专家 + 32.8 GiB PLE 表（合计约 103–113 GiB，建议 ≥128 GiB 内存，多副本需 `/dev/shm` ≥85 GiB）。
- **`numad exclusion requires noninteractive permission`：** 设置 `CPU_NUMA_POLICY=off`，或允许免密 `sudo` 调用 numad 客户端。
- 各路线专属的显存/NVLink 排查请参见 [`routes/`](routes/) 下对应 README。

## 开发

补丁流程、新增路线、实验工作树、测试与诊断：[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)。

## 上游与模型署名

封装代码和补丁：[MIT](LICENSE)。[Strata](https://github.com/Niko1221/Strata)（MIT）及其内置组件在 `vendor/strata/` 中保留许可证；[upstream.json](upstream.json) 记录固定版本和补丁顺序。权重与草稿模型请分别从 OrcaRouter、Unsloth、RadixArk/Inco 与 Strata 发布页单独下载；许可以各自页面为准。结果仅适用于所列检查点和设置。
