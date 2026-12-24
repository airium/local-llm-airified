# 路线：`qwen3.8fn-sm75-dp-tp2-strata`

[English](README.md) · [简体中文](README.zh-CN.md) · [仓库总览](../../README.zh-CN.md)

面向 **Qwen3.8-Flash-Next**（`Q4_K_M`）的可扩展多卡低延迟并发部署方案，运行在 **任意偶数 `N ≥ 4` 张 NVLink 互联的 22 GiB RTX 2080 Ti（SM75）**（如 `0-1` 与 `2-3`）上，通过 `--gpu` **自动扩展双卡张量并行副本数（`DP=N/2 × TP=2`）**，搭配单个四节点 NUMA 本地化的 `/dev/shm` 共享专家 arena、`mmap` 共享 PLE 表、跨四节点条带化副本线程池、每组独立 256K INT8 KV 与 DFlash2 推测解码。

## 何时选择本路线

- **选择 `qwen3.8fn-sm75-dp-tp2-strata`：** 具备多组 NVLink、日常并发以每两组 **1–2 个用户/智能体** 为主且更看重 **单请求极致响应速度**：32K 首字仅 **10 秒**（单路 **3,289 tok/s**，2 并发 **6,327–6,604 tok/s**）、单路解码 **100–128 tok/s**，且四卡总内存仅占 **~104 GiB**（与单套双卡实例相当，256 GiB 主机仍余 ~152 GiB）。
- **选择 [`qwen3.8fn-sm75-dp-1gpu-strata`](../qwen3.8fn-sm75-dp-1gpu-strata/README.zh-CN.md)：** 常态化 **3–4 路同时请求**、使用 2–3 张卡跑 `DP=2/3`，或显卡之间无 NVLink 桥接。

## 目标配置

| 组件 | 默认值 |
| --- | --- |
| 目标模型 | [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF)，**Q4_K_M**（三个分片） |
| 并行方式 | **`N/2` 副本 × NVLink `--tp 2`**（`"replicas": "auto"`、`N ≥ 4` 偶数、`STRATA_PEER_HEAD_SPLIT=1`）；**`N/2` 路并发**（突发请求通过补丁 #7 路由修复均衡排队） |
| 共享内存布局 | **单份 `/dev/shm` 共享专家 arena（约 75 GiB）** 按 EPYC NPS4 四节点 100% 放置（补丁 #7）+ **`--ple-io mmap`** 共享 PLE 表（约 32.8 GiB）→ 总内存约 **100–104 GiB**（另附独立 arena 配置供 ≥256 GiB 主机使用） |
| CPU 调度 | `replica_cpus=true`、`replica_cpu_stripe=true`：每副本独占 32 个物理核并跨四 NUMA 节点均匀条带化（64 核 EPYC 上每节点 8 核）；可选 `REPLICA_HOST_CORES` 将每组主控线程绑到本地 PCIe NUMA 节点 |
| 专家缓存 | 每组 NVLink 均衡驻留 top-10,090 热专家（`4,913 + 5,177` 槽位，解码命中率 **92–97%**） |
| KV 与上下文 | **INT8** 全驻留显存，每副本 **262,144 单元**（两套独立 256K 上下文） |
| 预填充 | **16,384 token** 分块（`--prefill 16384`；另提供 `32768` 配置以略微提升 128K 预填充） |
| 推测解码 | Strata **DFlash2** 草稿包，置信度 0.5 |
| 视觉 | 建议 `VISION_MODE=cpu` |
| 前缀缓存 | 各副本进程内内存检查点（`--prompt-cache 6`，每 16K token）；多副本模式下不启用磁盘 `persistent_cache` |

## 性能

在 **4× RTX 2080 Ti 22 GiB**（两组 `NV2` NVLink `0-1` 与 `2-3`、PCIe 3.0 x16、EPYC 7B13 NPS4、256 GiB DDR4-3200）上通过真实 `/v1/chat/completions` 流式接口实测（`reasoning_effort=none`、贪心采样、每次请求唯一冷前缀 `cached_tokens=0`、每请求 **1,024 个自然输出 token**）：

| 方案 | 剩余内存（swap） | 启动时间 | C=1 32K 代码（PP / TG） | C=1 32K 文章（PP / TG） | C=2 32K 耗时（总 PP / 总 TG） | C=4 32K 耗时（TTFT · 总 PP · 单路 TG） | C=2 128K 耗时（总 PP / 总 TG） | C=4 128K 耗时（TTFT · 总 PP · 单路 TG） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **默认（`dp-tp2-16k-hcnative-shared`，4 卡）** | **151.8 GiB (0)** | **36 s** | **3288.9 / 127.7** | **3258.0 / 100.1** | **20.2 s** (**6327 / 236.3**) | **40.2 s** (`10.5..30.9s` · 4240 · **109.8×2**) | **50.6 s** (**6425 / 227.4**) | **101.6 s** (`41.2..93.3s` · 5618 · **109.6×2**) |
| `dp-tp2-32k-hcnative-shared` | 151.0 GiB (0) | 34 s | 3292.0 / 122.0 | 3260.1 / 99.9 | 20.1 s (6348 / 233.2) | 41.0 s (`10.5..31.0s` · 4234 · 113.6×2) | **49.2 s** (**6604 / 224.2**) | **99.7 s** (`40.2..91.2s` · **5749** · 109.3×2) |
| `dp-tp2-16k-hcnative-private`（双份独立 arena） | 75.6 GiB (0) | 38 s | 3294.7 / 109.0 | 3282.9 / 91.0 | 20.9 s (6396 / 211.4) | 40.0 s (`10.3..30.4s` · 4317 · 108.1×2) | 50.9 s (6438 / 212.8) | 101.4 s (`41.0..91.0s` · 5764 · 110.6×2) |
| 上游原始 `dp2-tp2` 共享（补丁 #7 之前） | 151.7 GiB (0) | 40 s | 3299.0 / 105.5 | 3221.4 / 85.1 | *r0 崩溃* | 83.4 s *（单副本）* | 51.3 s (6440 / 185.0) | 154.9 s *（1+3 失衡）* |
| 参考：`DP=4` 共享 + `--kv-grow`（`qwen3.8fn-sm75-dp-1gpu-strata`） | 143.4 GiB (0) | 36 s | 1697.8 / 99.2 | 1726.1 / 78.7 | 32.5 s (3428 / 173.9) | **34.5 s** (`19.3..19.7s` · **6671** · **77.5×4**) | 85.4 s (3673 / 167.2) | **87.6 s** (`70.8..73.1s` · **7171** · **74.0×4**) |
| 参考：双卡 `2gpu-tp2`（同接口） | ~152 GiB (0) | 23 s | 3290.9 / 125.3 | 3224.2 / 96.3 | — | — | *C=1：3268 / 125.2（代码），3260 / 97.7（文章）* | — |

在 `C=4` 时，`DP=2 × TP=2` 分两波并行处理（每波 2 路同时在途），因此前两路立即可达 `10.5 s` / `41.2 s` TTFT，后两路紧随其后完成。

### 补丁 #7 的关键改进

- **根除上游共享 arena 启动竞态崩溃：** 未修改上游并行启动时，`posix_fallocate` 与 `cudaHostRegister` 产生竞态（`EINVAL`），导致副本 0 未能固定全部切片并在首次自适应回填时崩溃（`C=2 32K`）。补丁 #7 通过 `flock` 加原子就绪栅栏确保四个 NUMA 切片全部 100% 放置完成后再由各副本注册。
- **修复 128K 冷提示排队失衡：** 未修改上游固定的 `LOAD_TOKENS = 3000` 小于微小 EWMA 偏差，导致 4 个冷 128K 请求以 1+3 堆积在单副本（`154.9 s`）。补丁 #7 保证均衡 2+2 排队（`101.6 s`，**提速 34.4%**）。
- **省一半内存且比双份独立 arena 更快：** 共享四节点 NUMA arena + 跨节点 32 核条带化在 C=2 32K/128K 达到 **236.3 / 227.4 tok/s**，比双份独立 arena **快 7–12%** 同时节省 **约 76 GiB 内存**。
- **峰值显存与功耗：** 每卡峰值 **21,408 MiB**（`20.91 GiB`，`32k` 预填充为 `21,432 MiB`）；四卡合计峰值功耗 **1,030 W**；剩余内存 **151.8 GiB**、**零 swap**。

## 快速启动

先在仓库根目录完成一次[共享环境部署与构建](../../README.zh-CN.md#部署)，然后：

```bash
# 可选：按需复制本路线默认配置模板并修改 GPU_DEVICES、PORT 等项
cp routes/qwen3.8fn-sm75-dp-tp2-strata/config.env.example routes/qwen3.8fn-sm75-dp-tp2-strata/config.env

# 使用根目录交互式菜单启动：
bash launcher.sh

# 或通过 CLI 直接启动（GPU_DEVICES 按 NVLink 配对排序：对0卡A,对0卡B,对1卡A,对1卡B,...）：
bash launcher.sh --route qwen3.8fn-sm75-dp-tp2-strata --print-config
bash launcher.sh --route qwen3.8fn-sm75-dp-tp2-strata --gpu 0,1,2,3 --port 3896
bash routes/qwen3.8fn-sm75-dp-tp2-strata/serve.sh --vision cpu
```

### 可选：按 PCIe 拓扑绑定各副本主控核（EPYC NPS4）

运行 `nvidia-smi topo -m` 确认哪些卡对通过 NVLink（`NV2`）互联及其 `NUMA Affinity`。可在 `routes/qwen3.8fn-sm75-dp-tp2-strata/config.env` 中设置各副本主控核（下例对应 64 核 EPYC 7B13 上 `0-1` 位于节点 3/2、`2-3` 位于节点 1/0）：

```bash
GPU_DEVICES=0,1,2,3
REPLICA_HOST_CORES=48,8
```

## 配置文件

所有配置位于 [`profiles/`](profiles/) 并继承自 [`presets/q4km-sm75-base.json`](../../engines/strata/presets/q4km-sm75-base.json)：

| 配置 | 用途 |
| --- | --- |
| `…-sm75-dp-tp2-16k-hcnative-shared`（**默认**） | `DP=auto × TP=2`（`N ≥ 4` 偶数 NVLink 配对）、四节点 NUMA 共享 `/dev/shm` arena、`mmap` PLE、跨四节点条带化绑核、`--prefill 16384`。兼顾 C=1–2 最低延迟与约 104 GiB 内存占用。 |
| `…-sm75-dp-tp2-32k-hcnative-shared` | 相同共享 arena 路线，改为 `--prefill 32768`（128K 预填充略快：C=2 达 `6,604 tok/s`，C=4 总耗时 `99.7 s`）。 |
| `…-sm75-dp-tp2-16k-hcnative-private` | 每副本独立四节点 NUMA 专家 arena（`replica_shared_arena=false`）；若 `/dev/shm` 不可用且主机内存 ≥256 GiB（2 副本约占 180 GiB）可选用。 |

## 故障排查

- **NVLink 配对顺序：** `GPU_DEVICES` 中每连续两张卡组成一个 `--tp 2` 副本。若配对显卡之间无 NVLink P2P，`--tp 2` 会拒绝启动；请按 `nvidia-smi topo -m` 调整顺序，或改用无需 NVLink 的 [`qwen3.8fn-sm75-dp-1gpu-strata`](../qwen3.8fn-sm75-dp-1gpu-strata/README.zh-CN.md)。
- **`/dev/shm` 容量：** 共享 arena 配置需确保 `df -h /dev/shm` 至少有 **85 GiB** 可用空间；若不可用可在 ≥256 GiB 主机切换至 `-private` 配置。
- 共享排查项（`sudo`、内存预算、`numad`）见[仓库总览 README](../../README.zh-CN.md#故障排查)。
