# 路线：`qwen3.8fn-sm75-1gpu-strata`

[English](README.md) · [简体中文](README.zh-CN.md) · [仓库总览](../../README.zh-CN.md)

面向 **Qwen3.8-Flash-Next**（`Q4_K_M`）的单卡部署方案，使用仓库共享的 Strata `0.1.78` SM75 构建运行在
**单张 22 GiB RTX 2080 Ti（SM75）** 上，默认启用 **32K 预填充块**、**VMM 弹性 KV↔专家显存共享（`--kv-grow`）**、完整 256K INT8 KV 上下文、DFlash2 推测解码、自适应显存专家缓存、内存专家卸载与可跨重启的 `v2` 持久前缀复用。

## 目标配置

| 组件 | 默认值 |
| --- | --- |
| 目标模型 | [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF)，**Q4_K_M**（三个分片） |
| 专家 | 48 层 × 512 个专家，每 token 路由 10 个；通过 `--kv-grow` 在 ≤16K 时驻留 **4,981 / 24,576 个槽位（20.3%，15.17 GiB 显存）**，随上下文动态缩至 32K **4,889**、128K **4,504**、满窗 262K **4,043** 槽位；其余由 CPU 计算 |
| KV 缓存 | **INT8** 全显存驻留，**弹性增长（`--kv-grow`）**：启动仅映射 `16,384` 单元（`0.23 GiB`），按 8K 步进最高扩至 `262,144` 单元（`3.09 GiB`），短请求后自动回收，不影响已捕获 CUDA Graph |
| 上下文 | **262144 个单元**（引擎内部保留 8 个） |
| 推测解码 | Strata **DFlash2** 草稿包，置信度 0.5 |
| 并行方式 | **单卡**（`tp=1`，`STRATA_PEER_HEAD_SPLIT=0`）；**一次处理一个请求** |
| 预填充 | **32768 token** 分块（`--prefill 32768`，预填充时临时借用 2,654 个缓存槽位 / 8.08 GiB；另保留 `auto` 8192 配置） |
| 视觉 | 建议 `VISION_MODE=cpu`（CPU 运行 F16 投影器），将显存尽量留给专家缓存 |
| 会话复用 | 原生 `v2` 单阶段（`0:48`）持久前缀快照（默认 `-persistent` 配置，已通过跨重启逐字节校验） |

## 性能

在空闲主机的 **单张 22 GiB RTX 2080 Ti**（SM75、PCIe 3.0 x16、EPYC 7B13 NPS4，两次全新进程均值）上，使用与 `qwen3.8fn-sm75-2gpu-tp2-strata` 完全相同的原始 token 测速脚本及 OrcaRouter `Q4_K_M` 检查点实测：

| 路线 | GPU 数 | 32K 代码 | 128K 代码 | 32K 文章 | 128K 文章 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **默认配置（`qwen3.8fn-sm75-1gpu-strata`，`--prefill 32768 --kv-grow`，客户端流式）** | **1** | **1958 / 102.34** | **1926 / 102.53** | **2041 / 81.03** | **1934 / 78.98** |
| *默认配置（引擎原生计数）* | *1* | *1962 / 102.23* | *1927 / 102.41* | *2045 / 81.00* | *1935 / 78.92* |
| *静态 KV `--prefill 32768`（空闲主机，两次均值）* | *1* | *1952 / 98.67* | *1906 / 99.24* | *1983 / 80.91* | *1907 / 76.55* |
| *早期 `auto`（8192）配置、同机并发竞争（28 核）* | *1* | *1221 / 91.50* | *1186 / 91.78* | *1236 / 63.26* | *1190 / 76.78* |
| 双卡 2080 Ti `0.1.78` SM75 层切分（无竞争） | 2 | 2137 / 91.43 | 2465 / 93.87 | 2186 / 79.12 | 2482 / 76.96 |
| 双卡 2080 Ti `0.1.78` NVLink TP2（`qwen3.8fn-sm75-2gpu-tp2-strata`） | 2 | 3333 / 121.25 | 3288 / 122.80 | 3412 / 106.34 | 3302 / 102.74 |

单元格为 **预填充 / 解码 token/s**，测试条件为 **32768 或 131072 冷输入 token + 1024 自然输出 token**（贪心采样、正常 EOS、无前缀复用、不计预热）。

### 实测资源、对齐与验证说明

- **显存与内存峰值：** 单张 22 GiB 2080 Ti 上为 **21,394 MiB**（`20.89 GiB`），加载后余 **861–863 MiB**，6-token CUDA Graph 捕获后余 **777–779 MiB**（峰值功耗 `304 W`）；256 GiB 主机余 **154.5 GiB** 内存（约占 **102 GiB**，四节点 NUMA 100.0% 本地化，零 swap，冷启动约 `21 s`）。普通 11 GiB 2080 Ti 无法运行此路线。
- **解码专家缓存命中率：** 启用 `--kv-grow` 后达 **76.5%–79.9%**（静态 KV 为 `72.0%–76.3%`），单卡代码解码突破 **102 tok/s**，32K 文章预填充突破 **2,040 tok/s**。
- **与 `dp-1gpu` 单并发对齐：** 在多副本并发测试使用的 `/v1/chat/completions` 流式接口下（聊天模板额外增加约 24 token，使 `32,792` 拆为两块 `16,396`，`131,096` 拆为五块 `26,219`），单卡启用 `--kv-grow` 实测 **1683 / 96.7**（32K 代码）、**1684 / 77.9**（32K 文章）、**1836 / 102.4**（128K 代码）、**1840 / 78.6**（128K 文章）——与 `qwen3.8fn-sm75-dp-1gpu-strata` C=1（`1698–1702 / 99.2–100.9`、`1726–1743 / 78.7–80.5`）误差约 1–2%。
- **262K 满窗扩容与回收校验：** 在同一进程内验证 `短请求 → 32K → 260,220 token 大海捞针 → 短请求` 全周期（专家槽位 `4,979 → 4,887 → 4,043 → 4,979`），准确召回 `ORBIT-9421`，峰值显存 `21,392 MiB`、零 swap，随后 KV 自动回收至 `8,192` 单元。
- **跨重启前缀复用（`STRATA_SESSION_VERIFY=1`）：** 在 `>16K` 对话上通过 `--kv-grow` + `v2` 单阶段（`0:48`）逐字节校验：全新进程 `RESTORE` 时自动将 KV 从 `16K` 扩至 `24K`（`869 ms`），复用 **23,466 / 23,492** token（`cached_tokens=23466`），单轮耗时由 `13.33 s` 降至 `2.05 s`。

## 快速启动

先在仓库根目录完成一次[共享环境部署与构建](../../README.zh-CN.md#部署)，然后：

```bash
# 可选：按需复制本路线默认配置模板并修改 GPU_DEVICES、PORT 等项
cp routes/qwen3.8fn-sm75-1gpu-strata/config.env.example routes/qwen3.8fn-sm75-1gpu-strata/config.env

# 使用根目录交互式菜单启动：
bash launcher.sh

# 或通过 CLI 直接启动：
bash launcher.sh --route qwen3.8fn-sm75-1gpu-strata --gpu 0 --port 3894 --print-config
bash launcher.sh --route qwen3.8fn-sm75-1gpu-strata --gpu 0 --port 3894
bash routes/qwen3.8fn-sm75-1gpu-strata/serve.sh --gpu 2 --port 3894
```

如果在同一台 64 核 EPYC 主机上与另一套双卡实例并行运行，可在 `routes/qwen3.8fn-sm75-1gpu-strata/config.env` 中绑定互不重叠的 CPU 核心（`STRATA_HOST_CORE` 支持 `first`、`last` 或对齐显卡本地 PCIe NUMA 节点的数字核号）：

```bash
STRATA_HOST_CORE=last
STRATA_POOL_CORES=9-15,24-30,40-46,56-62
```

## 配置文件

所有配置位于 [`profiles/`](profiles/)：

| 配置 | 用途 |
| --- | --- |
| `…-sm75-1gpu-32k-hcnative-persistent`（**默认**） | 单张 22 GiB SM75 显卡、`--prefill 32768`、弹性 `--kv-grow`、原生 HC 读取、SM75 内核、已验证的持久 `v2` 前缀。 |
| `…-sm75-1gpu-32k-hcnative` | 相同的 32K 预填充 + `--kv-grow` 单卡 SM75 路线，但不启用自动磁盘前缀快照。 |
| `…-sm75-1gpu-auto-persistent` | 保守静态 KV `auto`（`8192` token）预填充配置加持久 `v2` 前缀（任意配置均可通过 `STRATA_KV_GROW=0` 关闭 `--kv-grow`）。 |
| `…-sm75-1gpu-auto` | 保守静态 KV `auto`（`8192` token）预填充配置，但不启用自动磁盘前缀快照。 |
