# 路线：`qwen3.8fn-sm75-2gpu-tp2-strata`

[English](README.md) · [简体中文](README.zh-CN.md) · [仓库总览](../../README.zh-CN.md)

面向 **Qwen3.8-Flash-Next**（`Q4_K_M`）的旗舰单请求部署方案，运行在 **两张 NVLink 互连的 22 GiB
RTX 2080 Ti（SM75）** 上，采用张量并行（`--tp 2`）、内存专家卸载、完整 256K INT8 KV 上下文、DFlash2
推测解码、CPU/GPU 图像输入，以及可跨重启的自动 `v2` 前缀复用。同时内置面向非 NVLink 或非对称双卡的层切分备选配置。

## 目标配置

| 组件 | 默认值 |
| --- | --- |
| 目标模型 | [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF)，**Q4_K_M**（三个分片） |
| 专家 | 48 层 × 512 个专家，每个 token 路由 10 个；最热的 10,090 个专家均衡驻留双卡显存缓存（`4,913 + 5,177`），其余由 CPU 从内存计算 |
| KV 缓存 | **INT8**，全部在 GPU 上 |
| 上下文 | **262144 个单元**（引擎内部保留 8 个），包括文本输入、图像输入和输出 |
| 推测解码 | Strata **DFlash2** 草稿包，置信度 0.5 |
| 并行方式 | 双卡 **NVLink 张量并行（`--tp 2`）** 覆盖全部 48 层，Q6_K 输出头双卡切分；**一次处理一个请求** |
| 预填充 | **16384 token** 分块（`STRATA_PREFILL_RING=128`） |
| 视觉 | F16 投影器在 **CPU** 上运行（Strata 自研视觉塔）；每张图最多 **1024 个视觉 token**（`VISION_MODE=gpu` 时为 4096） |
| 会话复用 | **自动持久前缀快照**（覆盖两个 TP2 rank `tp2:0:48,0:48` 与 DFlash2 谱系的 `v2` 多卡格式），默认开启 |

## 性能

升级后的 **NVLink TP2 默认配置**（基于 `v0.2.29` 之后的引擎 `0.1.78`）相比上一代引擎 `0.1.59.1` 层切分默认配置**预填充快 +28.9–52.2%、解码快 +23.8–31.6%**，相比未修改的上游引擎 `0.1.78` **预填充快 +64.6–92.6%、解码快 +39.1–42.6%**。

| 方案 | 32K 代码 | 128K 代码 | 32K 文章 | 128K 文章 |
| --- | ---: | ---: | ---: | ---: |
| 上游发布引擎 0.1.58，Orca 指南设置（512 token 预填充） | 406.0 / 78.75 | 397.5 / 75.30 | 414.6 / 65.62 | 401.7 / 61.61 |
| 历史源码构建，未修改算子，自动预填充分块 | 1644.1 / 77.0 | 1697.0 / 75.4 | 1648.6 / 64.8 | 1700.2 / 61.8 |
| 上游引擎 0.1.78（`3c18849d`），未修改（层切分） | 1730 / 87.17 | 1997 / 87.35 | 1787 / 74.56 | 2002 / 72.87 |
| 引擎 0.1.78 加 SM75 层切分移植补丁 | 2137 / 91.43 | 2465 / 93.87 | 2186 / 79.12 | 2482 / 76.96 |
| 上一代引擎 0.1.59.1 默认配置（24/24 层切分，原生 HC） | 2207 / 96.49 | 2550 / 99.21 | 2242 / 80.78 | 2556 / 81.40 |
| **默认配置（`v0.2.29` 之后，引擎 0.1.78，NVLink TP2）** | **3333 / 121.25** | **3288 / 122.80** | **3412 / 106.34** | **3302 / 102.74** |

单元格为 **预填充 / 解码 token/s**：**32768 或 131072 个输入 token，1024 个自然输出 token**，贪心采样，正常 EOS，单请求，无前缀复用，不计模型加载和预热。默认配置、SM75 层切分移植版与上一代 `0.1.59.1` 默认配置均取两次全新进程运行的平均值；未修改的 `0.1.78` 为同一次对比的单次结果。

完整窗口文本与 CPU 视觉运行峰值：**每张卡 20.86 / 20.91 GiB**（NVML 进程显存，不含驱动保留；总计约 **21.5 GiB**，每卡至少留有 1.09 GiB 余量），**进程常驻内存 112.4–112.7 GiB**（解码专家缓存命中率 92–97%）。

## 快速启动

先在仓库根目录完成一次[共享环境部署与构建](../../README.zh-CN.md#部署)，然后配置并启动：

```bash
# 可选：按需复制本路线默认配置模板并修改 GPU_DEVICES、PORT 等项
cp routes/qwen3.8fn-sm75-2gpu-tp2-strata/config.env.example routes/qwen3.8fn-sm75-2gpu-tp2-strata/config.env

# 使用根目录交互式菜单启动：
bash launcher.sh

# 或通过 CLI 直接启动本路线：
bash launcher.sh --route qwen3.8fn-sm75-2gpu-tp2-strata --print-config
bash launcher.sh --route qwen3.8fn-sm75-2gpu-tp2-strata --gpu 0,1
bash routes/qwen3.8fn-sm75-2gpu-tp2-strata/serve.sh --vision gpu
```

**请以普通用户运行，不要使用 `sudo`。**

## 配置文件

所有配置位于 [`profiles/`](profiles/)：

| 配置 | 用途 |
| --- | --- |
| `…-sm75-tp2-16k-hcnative-persistent`（**默认**） | 双卡 NVLink 张量并行（`--tp 2`）、16384 token 预填充、双卡切分 Q6_K 输出头、原生 HC 读取、SM75 内核、多卡持久前缀。适用于 NVLink 互连的对称 22 GiB SM75 双卡。 |
| `…-sm75-tp2-16k-hcnative` | 相同的 NVLink TP2 路线，但不启用自动磁盘前缀快照。 |
| `…-trim24-fused-hcnative-persistent`（**24/24 备选**） | 固定 24/24 层切分、按阶段加载稠密权重、原生 HC 读取、SM75 融合、持久前缀。适用于无 NVLink 的对称 22 GiB 双卡。 |
| `…-sm75-tcwide-c50-persistent`（**自动切分备选**） | 自动层切分，使用 SM75 算子和持久前缀。适用于非对称或其他显卡组合。 |
| `…-trim24-fused-persistent` | 固定 24/24 层切分，但不使用原生超连接读取。 |
| `…-sm75-tcwide-c50` | 自动层切分，但不使用持久前缀。 |
| `q4km-int8kv-256k-dflash2` | 原始算子基线，DFlash 置信度 0.35。 |

## 验证

在参考主机（两张 22 GiB RTX 2080 Ti NVLink `NV2`、EPYC 7B13 NPS4、256 GiB DDR4-3200）通过：

- **完整窗口：** `261,112` 个冷输入（`3,136 tok/s`）+ `1,024` 个自然输出 token（`91.7 tok/s`），填满全部 `262,136` 个可用单元；成功找回目标标签（`ORBIT-7319`）；峰值每卡 `20.86 / 20.91 GiB` 显存、`112.42 GiB` 常驻内存。
- **重启复用（`STRATA_SESSION_VERIFY=1` 双卡逐字节精确一致）：** 全新进程分别复用 `6,213`（文章）、`8,041`（代码）、`16,384`（来自 `22,383` token 会话的 16K 周期分支检查点），以及 `serve.sh` 实测复用 `8,242` token，原生计数与 API `cached_tokens` 一致；`cache_prompt: false`、`strata_checkpoint: false`、CPU 视觉及跨重启手动 `/slots/0` 保存/恢复均通过。
- **质量：** `31/31` 项功能任务与 `8/8` 个执行验证的 Python 函数；104 提示词 logits 对比（`top1=0.93`，`4/4` 长提示词 `top1_equal=true`）；25 篇保留文档共 `12,295` token 的教师强制下一 token 损失相比基线 **`-0.0016` nats**（95% 区间 `−0.0052` 至 `+0.0020`，`force_check=PASS`）。
- **CPU 视觉：** `/v1/chat/completions` 上 `3/3` 图像检查通过，另加进程内重复图像复用（`498/505`）。

## 故障排查

- **启动时显存不足或无 NVLink：** 有其他进程占用显卡、显卡间无 NVLink P2P 或显存小于 22 GiB；请改用层切分备选配置（`--profile q4km-int8kv-256k-dflash2-sm75-tcwide-c50-persistent`）并检查 `--print-config`。
- **正常启动日志标志：** `--tp 2 active over NVLink`、均衡专家缓存大小（`4913 + 5177`）、`STRATA_PEER_HEAD_SPLIT=1`、`STRATA_HC_NATIVE=1: 288 … read natively` 及四节点 NUMA 布局。
- 通用故障排查（`sudo`、内存预算、`numad`）见[仓库 README](../../README.zh-CN.md#故障排查)。
