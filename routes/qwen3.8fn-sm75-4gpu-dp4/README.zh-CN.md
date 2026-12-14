# 路线：`qwen3.8fn-sm75-4gpu-dp4`

[English](README.md) · [简体中文](README.zh-CN.md) · [仓库总览](../../README.zh-CN.md)

面向 **Qwen3.8-Flash-Next**（`Q4_K_M`）的四卡最高并发部署方案，运行在 **四张 22 GiB RTX 2080 Ti（SM75）** 上，采用 **四副本数据并行（`DP=4`，每副本单卡）**、单个四节点 NUMA 本地化的 `/dev/shm` 共享专家 arena、`mmap` 共享 PLE 表、跨四节点条带化的副本 CPU 线程池、32K 预填充块、每卡独立 256K INT8 KV 与 DFlash2 推测解码。

## 何时选择本路线

- **选择 `qwen3.8fn-sm75-4gpu-dp4`：** 需要同时服务 **3–4 个并发用户/智能体** 或追求最高总吞吐量（四路并发总预填充 **6,481–7,098 tok/s**、总解码 **278–288 tok/s**），首 token 延迟平稳无排队，且 **无需 NVLink**。
- **选择 [`qwen3.8fn-sm75-4gpu-dp2-tp2`](../qwen3.8fn-sm75-4gpu-dp2-tp2/README.zh-CN.md)：** 日常并发以 **1–2 路** 为主且更看重单请求低延迟（拥有两组 NVLink 时，单请求首字速度约 2 倍、解码快约 30%）。

## 目标配置

| 组件 | 默认值 |
| --- | --- |
| 目标模型 | [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF)，**Q4_K_M**（三个分片） |
| 并行方式 | **4 副本 × 1 GPU**（`DP=4`、`tp=1`、`STRATA_PEER_HEAD_SPLIT=0`）；**4 路并发请求**，无跨卡通信开销 |
| 共享内存布局 | **单份 `/dev/shm` 共享专家 arena（约 75 GiB）** 按 EPYC NPS4 四节点 100% 放置（补丁 #7）+ **`--ple-io mmap`** 共享 PLE 表（约 32.8 GiB）→ 四副本合计仅占 **~105–110 GiB 内存** |
| CPU 调度 | `replica_cpus=true`、`replica_cpu_stripe=true`：每个副本独占 16 个物理核并跨四个 NUMA 节点均匀条带化（64 核 EPYC 上每节点 4 核）；可选 `REPLICA_HOST_CORES` 将各副本主控线程绑到对应显卡的本地 PCIe NUMA 节点 |
| 专家缓存 | 每卡独立管理 **4,038 / 24,576 个槽位（16.4%，12.31 GiB 显存）** 自适应缓存 |
| KV 与上下文 | **INT8** 全驻留显存，每副本 **262,144 单元**（四套独立的 256K 上下文） |
| 预填充 | **32,768 token** 分块（`--prefill 32768`，预填充时借用 2,654 个缓存槽位；另提供 `16384` 配置） |
| 推测解码 | Strata **DFlash2** 草稿包，置信度 0.5（四副本同时保持开启） |
| 视觉 | 建议 `VISION_MODE=cpu`，让四张卡都保留完整专家缓存 |
| 前缀缓存 | 各副本进程内内存检查点（`--prompt-cache 6`，每 16K token）；多副本模式下不启用磁盘 `persistent_cache` |

## 性能

在 **4× RTX 2080 Ti 22 GiB**（SM75、PCIe 3.0 x16、EPYC 7B13 NPS4、256 GiB DDR4-3200）上通过真实 `/v1/chat/completions` 流式接口实测（`reasoning_effort=none`、贪心采样、每次请求唯一冷前缀 `cached_tokens=0`、每请求 **1,024 个自然输出 token**）：

| 方案 | 剩余内存（swap） | 启动时间 | C=1 32K 代码（PP / TG） | C=1 32K 文章（PP / TG） | C=2 32K 耗时（总 PP / 总 TG） | C=4 32K 耗时（TTFT · 总 PP · 单路 / 总 TG） | C=2 128K 耗时（总 PP / 总 TG） | C=4 128K 耗时（TTFT · 总 PP · 单路 / 总 TG） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **默认（`dp4-32k-hcnative-shared`）** | **146.0 GiB (0)** | **32 s** | **1644.5 / 97.2** | **1680.7 / 76.3** | **34.3 s** (3335 / 160.8) | **36.3 s** (`19.9..20.2s` · **6481** · **69.5 / 278.1**) | **86.5 s** (3626 / 165.5) | **89.9 s** (`71.2..73.9s` · **7098** · **72.0 / 288.0**) |
| `dp4-16k-hcnative-shared` | 147.1 GiB (0) | 32 s | 1399.0 / 94.1 | 1424.2 / 75.4 | 37.3 s (2834 / 160.8) | 40.1 s (`23.4..23.7s` · 5545 · 71.2 / 284.9) | 100.1 s (3033 / 166.6) | 104.6 s (`85.8..88.2s` · 5947 · 71.4 / 285.7) |
| `dp4` + 四节点 NUMA + `auto`（8K 预填充） | 147.5 GiB (0) | 36 s | 1064.8 / 100.1 | 1081.6 / 77.7 | 44.8 s (2147 / 159.3) | 47.3 s (`30.7..31.1s` · 4221 · 69.5 / 278.2) | 128.9 s (2270 / 165.8) | 131.6 s (`114.5..116.1s` · 4516 · 71.7 / 287.0) |
| 上游原始 `dp4` 共享（补丁 #7 之前） | 146.8 GiB (0) | 46 s | 1076.3 / 64.0 | 1074.6 / 52.6 | 53.9 s (2133 / 96.3) | 69.5 s (`31.4..32.2s` · 4070 · 31.8 / 127.4) | 138.0 s (2284 / 96.8) | 154.9 s (`116.5..118.5s` · 4423 · 32.2 / 128.9) |
| 参考：`PP=4 --batch 4`（18,483 槽位） | 151.9 GiB (0) | 40 s | 3973.9 / 89.8 | 3982.1 / 71.4 | 42.5 s (2644 / 87.7) | 63.7 s (`8.7..41.9s` · 3133 · 31.5 / 125.8) | 87.7 s (3769 / 72.5) | 139.2 s (`24.5..116.9s` · 4486 · 23.1 / 92.3) |
| 参考：`DP=2 × TP=2` 共享（补丁 #7） | 151.8 GiB (0) | 36 s | 3288.9 / 127.7 | 3258.0 / 100.1 | 20.2 s (6327 / 236.3) | 40.2 s (`10.5..30.9s` · 4240 · 109.8×2) | 50.6 s (6425 / 227.4) | 101.6 s (`41.2..93.3s` · 5618 · 109.6×2) |
| 参考：单卡 `1gpu`（`--prefill 32768`，同接口） | 156.6 GiB (0) | 20 s | 1652.4 / 96.7 | 1649.4 / 78.6 | — | — | *C=1：1831 / 98.7（代码），1830 / 75.9（文章）* | — |

`总 PP` 为整波输入 token 数除以整波 TTFT 跨度；`总 TG` 为并发执行期间各请求流式解码速率之和（`DP=4` 下四路完全并行）。

### 实测提升与硬件要点

- **相较上游未改版 `DP=4`：并发解码提升 2.2 倍（`128.9 → 288.0 tok/s`），128K 预填充提升 60%（`4,423 → 7,098 tok/s`）**，将 4 并发 128K 整波耗时从 **154.9 s 压缩至 89.9 s**，4 并发 32K 从 **69.5 s 压缩至 36.3 s**。
- **峰值显存与功耗：** 单卡峰值 **21,394 MiB**（`20.89 GiB`，6-token CUDA Graph 后余 **777–861 MiB**）；四卡合计峰值功耗 **1,133 W**；256 GiB 主机仍余 **146.0 GiB 内存**、**零 swap**。
- **262K 满窗容量验证（`--prefill 32768`）：** 实测 **260,651 冷输入 token**（原生预填充 `1,796.4 tok/s`）+ `229` 输出 token（`74.0 tok/s`），准确召回验证口令 `ORBIT-9421`，峰值显存 `21,394 MiB`，剩余内存 `145.74 GiB`，零 swap。
- **为何不选 `PP=4 --batch 4`：** 尽管四卡流水线并行可在显存驻留 18,483 个专家（98.5% 命中率），但 `--batch` 会关闭 DFlash2（每窗口 1 token 而非约 3 token）并串行化预填充准入，导致 4 并发解码仅 `23–32 tok/s/路`（合计 `92–126 tok/s`）。

## 快速启动

先在仓库根目录完成一次[共享环境部署与构建](../../README.zh-CN.md#部署)，然后：

```bash
# 可选：添加本路线专属覆盖配置（共享路径自动继承自根目录 config.env）
cp routes/qwen3.8fn-sm75-4gpu-dp4/config.example.env routes/qwen3.8fn-sm75-4gpu-dp4/config.env

# 使用根目录交互式菜单启动：
bash launcher.sh

# 或通过 CLI 直接启动：
bash launcher.sh --route qwen3.8fn-sm75-4gpu-dp4 --print-config
bash launcher.sh --route qwen3.8fn-sm75-4gpu-dp4 --gpu 0,1,2,3 --port 3895
bash routes/qwen3.8fn-sm75-4gpu-dp4/serve.sh --vision cpu
```

### 可选：按 PCIe 拓扑绑定各副本主控核（EPYC NPS4）

运行 `nvidia-smi topo -m` 查看各显卡的 `NUMA Affinity` 列。可在 `routes/qwen3.8fn-sm75-4gpu-dp4/config.env` 中设置 `GPU_DEVICES` 与 `REPLICA_HOST_CORES`（需落在该副本条带化核集合内；下例对应 64 核 EPYC 7B13 上 GPU `3,2,1,0` 分别位于 NUMA 节点 `0,1,2,3`）：

```bash
GPU_DEVICES=3,2,1,0
REPLICA_HOST_CORES=0,20,40,60
```

## 配置文件

所有配置位于 [`profiles/`](profiles/)：

| 配置 | 用途 |
| --- | --- |
| `…-sm75-dp4-32k-hcnative-shared`（**默认**） | `DP=4`（4× 单卡）、四节点 NUMA 共享 `/dev/shm` arena、`mmap` PLE、跨四节点条带化绑核、`--prefill 32768`、原生 HC 读取、SM75 内核。 |
| `…-sm75-dp4-16k-hcnative-shared` | 相同 `DP=4` 共享方案，预填充改为 `--prefill 16384`（预填充借用更少专家槽位，适合需要更多显存余量的场景）。 |

## 故障排查

- **`/dev/shm` 容量：** 共享专家 arena 会在 `/dev/shm` 创建约 75 GiB 映射文件。请确认 `df -h /dev/shm` 至少有 **85 GiB** 可用空间（若系统默认 tmpfs 偏小，可执行 `mount -o remount,size=128G /dev/shm`）。
- **预期启动日志：** 四个副本日志（`r0..r3`）均应打印 `ArenaExpertSource: NUMA placement: node 0 … (100.0 % of its slices)` 以及 `strata cpu pool: NUMA split on: slice 0 = node 0 (4 threads) … slice 3 = node 3 (4 threads)`；整机冷启动约需 32–36 秒。
- 共享排查项（`sudo`、内存预算、`numad`）见[仓库总览 README](../../README.zh-CN.md#故障排查)。
