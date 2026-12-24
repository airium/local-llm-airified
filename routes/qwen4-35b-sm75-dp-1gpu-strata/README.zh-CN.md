# 路线：`qwen4-35b-sm75-dp-1gpu-strata`

[English](README.md) · [简体中文](README.zh-CN.md) · [仓库总览](../../README.zh-CN.md)

面向 **Qwen4-35B-A3B**（`Q8_0`，40 层主干）的可扩展多卡并发部署方案，支持任意 **`N ≥ 2` 张 22 GiB RTX 2080 Ti（SM75）** 显卡，启用 **按 `--gpu` 自动扩展的数据并行（`DP=N`，每卡 1 副本）**、单份四节点 NUMA `/dev/shm` 共享专家 arena（**34.4 GiB**）、`mmap` 共享 PLE 表、跨四节点条带化的副本 CPU 线程池、32K 预填充块、**VMM 弹性 KV↔专家显存共享（`--kv-grow`）**、原生 248K DFlash2 输出头（`STRATA_DF2_HEAD=native`）以及每卡独立 256K INT8 KV 上下文。

## 何时选择此路线

- **选择 `qwen4-35b-sm75-dp-1gpu-strata`：** 当你需要 **多路并发（`DP=2, 3, 4, …`）** 或 **没有 NVLink 桥接器** 时：在双卡（`DP=2`，`--gpu 2,3`）上并发处理两路 32K/128K 请求即可达到 **6,516–6,801 tok/s 聚合预填充** 与 **232.9–348.0 tok/s 聚合解码**——相对单卡 `1gpu` 接近 **2.0 倍线性扩展**——且总主机内存仅需 **57.15 GiB**。
- **选择 [`qwen4-35b-sm75-2gpu-tp2-strata`](../qwen4-35b-sm75-2gpu-tp2-strata/README.zh-CN.md)：** 当你拥有 NVLink 双卡且最看重单请求极致低延迟（`5,549–5,805 tok/s` PP、`170.6–223.1 tok/s` TG）时。

## 目标配置

| 组件 | 默认值 |
| --- | --- |
| 目标模型 | [Unsloth Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)，**Q8_0**（由 `qwen4_split_gguf.py` 从分片 1 切出 40 层主干 + 分片 2 `--ple-gguf`，启用原生稠密 GGUF arena） |
| 引擎几何构建 | `build/strata/sm75-q4lite/strata`（通过 `bash build.sh --geometry q4_lite` 或 `--geometry all` 编译 `-DSTRATA_GEOMETRY=q4_lite`） |
| 并行方式 | **`N` 副本 × 单卡**（`tp=1`，`"replicas": "auto"` → 按 `GPU_DEVICES` 数量自动启动 `N ≥ 2` 副本）；**`N` 路并发请求**，零卡间同步 |
| 共享内存布局 | **单份 `/dev/shm` 共享专家 arena（约 34.4 GiB）** 100% 分布于 EPYC NPS4 全部 4 个 NUMA 节点 + **`--ple-io mmap`** 共享 PLE → 总主机内存约 **57 GiB**（可在 **64 GiB 内存**主机运行） |
| CPU 调度 | `replica_cpus=true`、`replica_cpu_stripe=true`：自动将物理核心按 `N` 副本切分并跨四节点条带化；可选 `REPLICA_HOST_CORES` 将各副本主线程绑到对应显卡本地 PCIe NUMA 节点 |
| 专家 | 通过 `--kv-grow` + `STRATA_DF2_HEAD=native`，每卡在 ≤16K 时驻留 **5,362 / 10,240 槽位（52.4%，16.69 GiB 显存）**，满窗 262K 自动缩至 **4,596 槽位** |
| KV 缓存与上下文 | **INT8** 全显存驻留，**弹性增长（`--kv-grow`）**，每副本独立最高 **262,144 单元**（`N` 路独立 256K 上下文） |
| 预填充 | **32,768 token** 分块（`--prefill 32768`） |
| 推测解码 | **RadixArk DFlash2** `q4_0-selq4`（`213 MiB`，`tap=block-input`），`--spec 6`、`--draft-conf 0.35`、`STRATA_DF2_HEAD=native`（全部 `N` 副本同时启用） |
| 视觉 | 建议 `VISION_MODE=cpu`，让每张卡保留完整弹性专家缓存 |
| 前缀缓存 | 每副本独立进程内内存检查点（`--prompt-cache 6`，每 16K token）；多副本模式下不启用磁盘 `persistent_cache` |

## 性能

在 **双卡 22 GiB RTX 2080 Ti**（`DP=2`，`--gpu 2,3`，SM75、PCIe 3.0 x16、EPYC 7B13 NPS4、256 GiB DDR4-3200）上通过实时 `/v1/chat/completions` 流式接口实测（`reasoning_effort=none`、贪心采样、无缓存冷前缀 `cached_tokens=0`、每请求 **1,024 自然输出 token**）：

| 负载 | C=1 单并发（PP / TG） | C=2 总耗时 | C=2 聚合 PP | C=2 聚合 TG（单路 TG） | 相对 C=1 扩展比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **32K 代码** | 3,485 / 156.8 | **15.8 s** | **6,671.4** | **348.0**（`175.7 + 172.3`） | 1.91× PP · 2.22× TG |
| **32K 文章** | 3,372 / 122.0 | **17.9 s** | **6,801.4** | **254.4**（`124.0 + 130.4`） | 2.02× PP · 2.09× TG |
| **128K 代码** | 3,291 / 164.5 | **46.4 s** | **6,523.6** | **341.2**（`174.9 + 166.3`） | 1.98× PP · 2.07× TG |
| **128K 文章** | 3,282 / 114.1 | **49.1 s** | **6,516.3** | **232.9**（`115.2 + 117.7`） | 1.99× PP · 2.04× TG |

*同一 HTTP C=1 测试口径下的单卡 `qwen4-35b-sm75-1gpu-strata` 参考：* 32K 代码 `3,510 / 161.3`、32K 文章 `3,381 / 123.7`、128K 代码 `3,300 / 162.5`、128K 文章 `3,300 / 122.5`——与 `dp-1gpu` C=1 误差约 1–2%。

`聚合 PP` 为整波输入 token 数 / TTFT 跨度；`聚合 TG` 为并发流式解码速率之和。

### 实测资源预算（`DP=2`）

- **显存与功耗峰值：** **20.81 / 20.81 GiB**（每卡 `21,312 MiB`），双卡合计峰值功耗 **560.2 W**，冷启动 **19.0 s**（GPU 0,1 完全空闲）。
- **主机内存与 `/dev/shm` 峰值：** 主机内存占用 **57.15 GiB**（可用 `194.55 GiB`，**零 swap**），`/dev/shm` 共享 arena 占 **34.44 GiB**。请确保 `/dev/shm` 至少有 **40 GiB** 可用空间。
- **为何 Qwen4-35B-A3B 在 `DP=2` 下接近 2.0 倍线性扩展：** 单张 22 GiB 卡即可缓存 `5,362 / 10,240` 个专家（解码命中率 `93–95%`），剩余 5–7% 尾部的 CPU/内存带宽开销极小，多副本间几乎无竞争。

## 快速启动

先在仓库根目录完成一次[共享部署与 Qwen4-35B-A3B 准备](../../README.zh-CN.md#部署)（包括 `bash build.sh --geometry q4_lite` 或 `--geometry all`），然后：

```bash
# 可选：复制默认配置模板并修改 GPU_DEVICES、PORT 等项
cp routes/qwen4-35b-sm75-dp-1gpu-strata/config.env.example routes/qwen4-35b-sm75-dp-1gpu-strata/config.env

# 使用根目录交互式菜单启动：
bash launcher.sh

# 或通过 CLI 直接启动——传入任意 2 张及以上 GPU 自动确定 DP=N：
bash launcher.sh --route qwen4-35b-sm75-dp-1gpu-strata --gpu 2,3 --port 3895         # DP=2
bash launcher.sh --route qwen4-35b-sm75-dp-1gpu-strata --gpu 0,1,3 --port 3895       # DP=3
bash launcher.sh --route qwen4-35b-sm75-dp-1gpu-strata --gpu 0,1,2,3 --port 3895     # DP=4
bash routes/qwen4-35b-sm75-dp-1gpu-strata/serve.sh --gpu 2,3 --vision cpu
```

**请以普通用户运行，不要使用 `sudo`。**

## 配置文件

所有配置位于 [`profiles/`](profiles/) 并继承 [`presets/qwen4-q8-sm75-base.json`](../../engines/strata/presets/qwen4-q8-sm75-base.json)：

| 配置 | 用途 |
| --- | --- |
| `q8-int8kv-256k-dflash2-sm75-dp-1gpu-32k-shared`（**默认**） | `DP=auto`（`N× 单卡`，`N ≥ 2`）、四节点 NUMA 共享 `/dev/shm` arena、`mmap` PLE、四节点条带化 CPU 绑核、`--prefill 32768`、弹性 `--kv-grow`、`STRATA_DF2_HEAD=native`、SM75 Q8_0 内核。 |

## 故障排查

- **共享内存（`/dev/shm`）容量：** Qwen4-35B-A3B Q8_0 共享专家 arena 会在 `/dev/shm` 创建约 34.4 GiB 文件，请确认 `df -h /dev/shm` 至少剩余 **40 GiB**（若系统默认 tmpfs 偏小，可执行 `mount -o remount,size=64G /dev/shm`）。
- **正常启动日志标记：** 所有副本日志（`r0..r{N-1}`）均应出现 `ArenaExpertSource: NUMA placement: node 0 … (100.0 % of its slices)`、`elastic K/V: 16384 of 262144 cells in VRAM` 与 `5362 slots`。
- 通用故障排查（`sudo`、内存预算、`numad`）见[仓库 README](../../README.zh-CN.md#故障排查)。
