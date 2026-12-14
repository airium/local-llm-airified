# 路线：`qwen3.8fn-sm75-1gpu`

[English](README.md) · [简体中文](README.zh-CN.md) · [仓库总览](../../README.zh-CN.md)

面向 **Qwen3.8-Flash-Next**（`Q4_K_M`）的单卡部署方案，使用仓库共享的 Strata `0.1.78` SM75 构建运行在
**单张 22 GiB RTX 2080 Ti（SM75）** 上，默认启用 **32K 预填充块**、完整 256K INT8 KV 上下文、DFlash2 推测解码、自适应显存专家缓存、内存专家卸载与可跨重启的 `v2` 持久前缀复用。

## 目标配置

| 组件 | 默认值 |
| --- | --- |
| 目标模型 | [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF)，**Q4_K_M**（三个分片） |
| 专家 | 48 层 × 512 个专家，每个 token 路由 10 个；**4,038 / 24,576 个槽位（16.4%，12.31 GiB 显存）** 由 Strata 中覆盖率自适应缓存管理，其余由 CPU 从内存计算 |
| KV 缓存 | **INT8**，全部在 GPU 上 |
| 上下文 | **262144 个单元**（引擎内部保留 8 个） |
| 推测解码 | Strata **DFlash2** 草稿包，置信度 0.5 |
| 并行方式 | **单卡**（`tp=1`，`STRATA_PEER_HEAD_SPLIT=0`）；**一次处理一个请求** |
| 预填充 | **32768 token** 分块（`--prefill 32768`，预填充时临时借用 2,654 个缓存槽位 / 8.08 GiB；另保留 `auto` 8192 配置） |
| 视觉 | 建议 `VISION_MODE=cpu`（CPU 运行 F16 投影器），将显存尽量留给专家缓存 |
| 会话复用 | 原生 `v2` 单阶段（`0:48`）持久前缀快照（默认 `-persistent` 配置，已通过跨重启逐字节校验） |

## 性能

在空闲主机的 **单张 22 GiB RTX 2080 Ti**（SM75、PCIe 3.0 x16、EPYC 7B13 NPS4，两次全新进程均值）上，使用与 `qwen3.8fn-sm75-2gpu-tp2` 完全相同的原始 token 测速脚本及 OrcaRouter `Q4_K_M` 检查点实测：

| 路线 | GPU 数 | 32K 代码 | 128K 代码 | 32K 文章 | 128K 文章 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **默认配置（`qwen3.8fn-sm75-1gpu`，`--prefill 32768`，客户端流式）** | **1** | **1952 / 98.67** | **1906 / 99.24** | **1983 / 80.91** | **1907 / 76.55** |
| *默认配置（引擎原生计数）* | *1* | *1956 / 98.55* | *1908 / 99.08* | *1987 / 80.87* | *1909 / 76.48* |
| *早期 `auto`（8192）配置、同机并发竞争（28 核）* | *1* | *1221 / 91.50* | *1186 / 91.78* | *1236 / 63.26* | *1190 / 76.78* |
| 双卡 2080 Ti `0.1.78` SM75 层切分（无竞争） | 2 | 2137 / 91.43 | 2465 / 93.87 | 2186 / 79.12 | 2482 / 76.96 |
| 双卡 2080 Ti `0.1.78` NVLink TP2（`qwen3.8fn-sm75-2gpu-tp2`） | 2 | 3333 / 121.25 | 3288 / 122.80 | 3412 / 106.34 | 3302 / 102.74 |

单元格为 **预填充 / 解码 token/s**，测试条件为 **32768 或 131072 冷输入 token + 1024 自然输出 token**（贪心采样、正常 EOS、无前缀复用、不计预热）。

### 实测资源、对齐与验证说明

- **显存与内存峰值：** 单张 22 GiB 2080 Ti 上为 **21,394 MiB**（`20.89 GiB`），加载完成后余 **861 MiB**，6-token CUDA Graph 捕获后余 **777 MiB**（峰值功耗 `271 W`）；256 GiB 主机余 **156.6 GiB** 内存（占用约 **100 GiB**，四节点 NUMA 100.0% 本地化，零 swap，冷启动 `19.5 s`）。普通 11 GiB 2080 Ti 无法运行此路线。
- **解码专家缓存命中率：** 尽管显存仅驻留 16.4% 专家（`4,038` 槽位），解码命中率达 **72.0%–76.3%**，单卡代码解码反超双卡层切分（`98.7–99.2` 对比 `91.4–93.9 tok/s`），并达到双卡 NVLink TP2 的 75–81%。
- **与 `4gpu-dp4` 单并发对齐：** 在四卡并发测试使用的 `/v1/chat/completions` 流式接口下（聊天模板额外增加约 24 token，使 `32,792` token 跨过 `32,768` 分块边界变为两块 `16,396`，`131,096` 变为五块 `26,219`），单卡实测 **1652 / 96.7**（32K 代码）、**1649 / 78.6**（32K 文章）、**1831 / 98.7**（128K 代码）、**1830 / 75.9**（128K 文章）——与 `qwen3.8fn-sm75-4gpu-dp4` C=1（`1645 / 97.2`、`1681 / 76.3`）误差在 1–2% 以内。
- **262K 满窗校验：** 实测 **260,651 冷输入 token**（原生预填充 `1,796.4 tok/s`）+ `229` 输出 token（`74.0 tok/s`），准确召回验证口令 `ORBIT-9421`，峰值显存 `21,394 MiB`、零 swap。
- **跨重启前缀复用（`STRATA_SESSION_VERIFY=1`）：** 在 `q4km-int8kv-256k-dflash2-sm75-1gpu-32k-hcnative-persistent` 上通过 `v2` 单阶段（`0:48`）逐字节保存与恢复校验（保存 `246 ms`、恢复 `381 ms`）；全新进程复用 **6,361 / 6,386** token（`prompt_tokens_details.cached_tokens=6361`），单轮耗时从 `6.86 s` 降至 `1.44 s`。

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

如果在同一台 64 核 EPYC 主机上与另一套双卡实例并行运行，可在 `routes/qwen3.8fn-sm75-1gpu/config.env` 中绑定互不重叠的 CPU 核心（`STRATA_HOST_CORE` 支持 `first`、`last` 或对齐显卡本地 PCIe NUMA 节点的数字核号）：

```bash
STRATA_HOST_CORE=last
STRATA_POOL_CORES=9-15,24-30,40-46,56-62
```

## 配置文件

所有配置位于 [`profiles/`](profiles/)：

| 配置 | 用途 |
| --- | --- |
| `…-sm75-1gpu-32k-hcnative-persistent`（**默认**） | 单张 22 GiB SM75 显卡、`--prefill 32768`、原生 HC 读取、SM75 内核、已验证的持久 `v2` 前缀。 |
| `…-sm75-1gpu-32k-hcnative` | 相同的 32K 预填充单卡 SM75 路线，但不启用自动磁盘前缀快照。 |
| `…-sm75-1gpu-auto-persistent` | 保守 `auto`（`8192` token）预填充配置（借用更少专家槽位）加持久 `v2` 前缀。 |
| `…-sm75-1gpu-auto` | 保守 `auto`（`8192` token）预填充配置，但不启用自动磁盘前缀快照。 |
