# 路线：`qwen3.8fn-sm75-1gpu`

[English](README.md) · [简体中文](README.zh-CN.md) · [仓库总览](../../README.zh-CN.md)

面向 **Qwen3.8-Flash-Next**（`Q4_K_M`）的单卡部署方案，使用仓库共享的 Strata `0.1.78` SM75 构建运行在
**单张 22 GiB RTX 2080 Ti（SM75）** 上，支持完整 256K INT8 KV 上下文、DFlash2 推测解码、自适应显存专家缓存与内存专家卸载。

## 目标配置

| 组件 | 默认值 |
| --- | --- |
| 目标模型 | [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF)，**Q4_K_M**（三个分片） |
| 专家 | 48 层 × 512 个专家，每个 token 路由 10 个；**4,038 / 24,576 个槽位（16.4%，12.31 GiB 显存）** 由 Strata 中覆盖率自适应缓存管理，其余由 CPU 从内存计算 |
| KV 缓存 | **INT8**，全部在 GPU 上 |
| 上下文 | **262144 个单元**（引擎内部保留 8 个） |
| 推测解码 | Strata **DFlash2** 草稿包，置信度 0.5 |
| 并行方式 | **单卡**（`tp=1`，`STRATA_PEER_HEAD_SPLIT=0`）；**一次处理一个请求** |
| 预填充 | `auto`（22 GiB 2080 Ti 上自动选择 **8192 token** 分块，借用 912 个缓存槽位 / 2.76 GiB） |
| 视觉 | 建议 `VISION_MODE=cpu`（CPU 运行 F16 投影器），将显存尽量留给专家缓存 |
| 会话复用 | 原生 `v2` 单阶段（`0:48`）持久前缀快照（默认 `-persistent` 配置；详见下文说明） |

## 性能

在 **单张 22 GiB RTX 2080 Ti**（SM75、PCIe 3.0 x16、EPYC 7B13 NPS4）上使用相同 OrcaRouter `Q4_K_M` 检查点测得，与双卡基线对比如下：

| 路线 | GPU 数 | 32K 代码 | 128K 代码 | 32K 文章 | 128K 文章 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **本路线（`qwen3.8fn-sm75-1gpu`，客户端流式）** | **1** | **1220.5 / 91.50** | **1185.9 / 91.78** | **1235.8 / 63.26** | **1190.2 / 76.78** |
| *本路线（引擎原生计数）* | *1* | *1222.0 / 91.40* | *1186.5 / 91.67* | *1237.5 / 63.25* | *1190.8 / 76.72* |
| 双卡 2080 Ti `0.1.78` SM75 层切分（无竞争） | 2 | 2137 / 91.43 | 2465 / 93.87 | 2186 / 79.12 | 2482 / 76.96 |
| 双卡 2080 Ti `0.1.78` NVLink TP2（`qwen3.8fn-sm75-2gpu-tp2`） | 2 | 3333 / 121.25 | 3288 / 122.80 | 3412 / 106.34 | 3302 / 102.74 |

单元格为 **预填充 / 解码 token/s**，测试条件为 **32768 或 131072 冷输入 token + 1024 自然输出 token**（贪心采样、正常 EOS、无前缀复用、不计预热）。

### 实测资源与并发说明

- **显存峰值：** 单张 22 GiB 2080 Ti 上为 **21,360 MiB**（`20.86 GiB`），模型加载完成后剩余 **895 MiB**，6-token CUDA Graph 捕获后剩余 **811 MiB**。普通 11 GiB 2080 Ti 无法运行此配置。
- **解码专家缓存命中率：** 尽管显存仅驻留 16.4% 的专家（`4,038` 槽位），四组测试的解码命中率仍达 **72.0%–75.4%**，单卡代码和 128K 文章解码速度与双卡层切分持平，达到双卡 TP2 的约 75%。
- **测量条件：** 测试启用了互不重叠的 CPU 核心绑定（`STRATA_HOST_CORE=last`、`STRATA_POOL_CORES=9-15,24-30,40-46,56-62`，四节点 NUMA 本地化率 96.5–100%）；在 `128k-prose`、`32k-code`、`128k-code` 期间，同一主机 GPU 0/1 上的另一 TP2 实例正在并发处理真实流量（两实例同时驻留时主机仍余 72.0 GiB 内存、零 swap）。`32k-prose` 运行时 GPU 0/1 处于空闲，较低解码速率来自较低的 DFlash2 接受率（`62.5%` 对比 `67.7%`）和初始自适应缓存预热（`34.4` 对比 `29.5 ms/window`）。
- **持久化说明：** `-persistent` 配置使用引擎原生的 `v2` 单阶段（`0:48`）编解码格式；上述测速矩阵为冷启动（`--prompt-cache 0`），单卡跨重启复用尚未单独重测计时。

## 快速启动

先在仓库根目录完成一次[共享环境部署与构建](../../README.zh-CN.md#部署)，然后：

```bash
# 可选：添加本路线专属覆盖配置（共享路径自动继承自根目录 config.env）
cp routes/qwen3.8fn-sm75-1gpu/config.example.env routes/qwen3.8fn-sm75-1gpu/config.env

# 使用根目录交互式菜单启动：
bash launcher.sh

# 或通过 CLI 直接启动：
bash launcher.sh --route qwen3.8fn-sm75-1gpu --gpu 0 --port 3894 --print-config
bash launcher.sh --route qwen3.8fn-sm75-1gpu --gpu 0 --port 3894
bash routes/qwen3.8fn-sm75-1gpu/serve.sh --gpu 2 --port 3894
```

如果在同一台 64 核 EPYC 主机上与另一套双卡实例并行运行，可在 `routes/qwen3.8fn-sm75-1gpu/config.env` 中绑定互不重叠的 CPU 核心：

```bash
STRATA_HOST_CORE=last
STRATA_POOL_CORES=9-15,24-30,40-46,56-62
```

## 配置文件

所有配置位于 [`profiles/`](profiles/)：

| 配置 | 用途 |
| --- | --- |
| `…-sm75-1gpu-auto-persistent`（**默认**） | 单张 22 GiB SM75 显卡、`auto` 预填充（`8192` token）、原生 HC 读取、SM75 内核、持久 `v2` 前缀。 |
| `…-sm75-1gpu-auto` | 相同的单卡 SM75 路线，但不启用自动磁盘前缀快照。 |
