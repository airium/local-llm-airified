# 路线：`qwen4-35b-sm75-1gpu-strata`

[English](README.md) · [简体中文](README.zh-CN.md) · [仓库总览](../../README.zh-CN.md)

面向 **Qwen4-35B-A3B**（`Q8_0`，40 层主干）的单卡部署方案，使用 `q4_lite` SM75 构建（`build/strata/sm75-q4lite/strata`）运行在 **单张 22 GiB RTX 2080 Ti（SM75）** 上，默认启用 **32K 预填充块**、**VMM 弹性 KV↔专家显存共享（`--kv-grow`）**、**零显存开销的原生 248K DFlash2 输出头（`STRATA_DF2_HEAD=native`）**、完整 256K INT8 KV 上下文、自适应显存专家缓存（`5,362` 槽位、**93.0–94.7%** 解码命中率）、内存专家卸载与可跨重启的 `v2` 持久前缀复用。

## 目标配置

| 组件 | 默认值 |
| --- | --- |
| 目标模型 | [Unsloth Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)，**Q8_0**（由 `qwen4_split_gguf.py` 从分片 1 切出 40 层主干 + 分片 2 `--ple-gguf`，启用原生稠密 GGUF arena） |
| 引擎几何构建 | `build/strata/sm75-q4lite/strata`（通过 `bash build.sh --geometry q4_lite` 或 `--geometry all` 编译 `-DSTRATA_GEOMETRY=q4_lite`） |
| 专家 | 40 层 × 256 个专家，每 token 路由 8 个；通过 `--kv-grow` + `STRATA_DF2_HEAD=native` 在 ≤16K 时驻留 **5,362 / 10,240 槽位（52.4%，16.69 GiB 显存）**，满窗 262K 动态缩至 **4,596 槽位**（32K–128K 解码命中率 **93.0–94.7%**）；其余由 CPU 从内存计算 |
| KV 缓存 | **INT8** 全显存驻留，**弹性增长（`--kv-grow`）**：启动仅映射 `16,384` 单元（`0.20 GiB`），按 8K 步进最高扩至 `262,144` 单元（`2.58 GiB`），短请求后自动回收，不破坏已捕获 CUDA Graph |
| 上下文 | **262,144 个单元**（引擎内部保留 8 个） |
| 推测解码 | **RadixArk DFlash2** `q4_0-selq4`（`213 MiB`，`tap=block-input`），`--spec 6`、`--draft-conf 0.35`、`--spec-min-p 0.5`、**`STRATA_DF2_HEAD=native`**（省去 213 MiB 剪枝草稿头，换回 +70 专家槽位并解锁完整 248K 词表） |
| 并行方式 | **单卡**（`tp=1`，`STRATA_PEER_HEAD_SPLIT=0`）；**一次处理一个请求** |
| SM75 Q8_0 内核 | 原地打包 Q8_0 + `T≥2` INT8 TC 稠密投影、Turing `m8n8k16` INT8 TC 超连接（`STRATA_HC_Q8=1`、`STRATA_HC_Q8_TC=1`）、`STRATA_GU_NT512=1`、`STRATA_ADAPT_LAG=2` |
| 预填充 | **32,768 token** 分块（`--prefill 32768`，预填充期间临时借用 1,958 槽位 / 6.09 GiB） |
| 视觉 | 建议 `VISION_MODE=cpu`（CPU 运行 F16 投影器），将显存尽量留给专家缓存 |
| 会话复用 | 原生 `v2` 单阶段（`0:40`）持久前缀快照（默认 `-persistent` 配置，已通过 `--kv-grow` 跨重启逐字节校验） |

## 性能

在空闲主机的 **单张 22 GiB RTX 2080 Ti**（SM75、PCIe 3.0 x16、EPYC 7B13 NPS4、256 GiB DDR4-3200）上实测 Unsloth `Qwen4-35B-A3B` `Q8_0`：

| 路线 / 测试口径 | GPU 数 | 32K 代码 | 128K 代码 | 32K 文章 | 128K 文章 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **默认单卡（原始 token，两次全新进程均值）** | **1** | **3,544.7 / 177.30** | **3,336.1 / 156.86** | **3,412.7 / 129.46** | **3,320.1 / 125.77** |
| **默认单卡（`/v1/chat/completions` 客户端流式 C=1）** | **1** | **3,510 / 161.3** | **3,300 / 162.5** | **3,381 / 123.7** | **3,300 / 122.5** |
| *默认单卡（`/v1/chat/completions`，引擎原生计数）* | *1* | *3,526 / 161.1* | *3,309 / 162.3* | *3,395 / 123.6* | *3,309 / 122.5* |
| 参考：`qwen4-35b-sm75-dp-1gpu-strata`（双卡 `DP=2`，C=1） | 2 | 3,485 / 156.8 | 3,291 / 164.5 | 3,372 / 122.0 | 3,282 / 114.1 |
| 参考：`qwen4-35b-sm75-2gpu-tp2-strata`（双卡 NVLink TP2，原始均值） | 2 | 5,805.4 / 223.12 | 5,581.2 / 208.86 | 5,715.3 / 170.64 | 5,549.0 / 170.67 |

单元格为 **预填充 / 解码 token/s**，测试条件为 **32,768 或 131,072 冷输入 token + 1,024 自然输出 token**（贪心采样、正常 EOS、零前缀复用、不计预热）。

### 实测收益、资源与验证说明

- **为何单卡首选 `STRATA_DF2_HEAD=native` + `--kv-grow` + `--prefill 32768`：** 在 `STRATA_FOLLOW_DIR` 同轨迹重放中，复用主模型原生 248K 输出头（`STRATA_DF2_HEAD=native`）省去 213 MiB 剪枝草稿头（增加 +70 专家槽位至 `5,362`），4 场景均值解码从 `130.6` 升至 `133.7 tok/s`（**32K 代码 +9.4 tok/s**：`156.4 → 165.8`，接受率 `77.6%`）；`--prefill 32768` 为 128K 预填充再增 `+61 tok/s`（`3,355 → 3,416`）且解码不变；`STRATA_ADAPT_LAG=2` 略优于 `lag=3`（`133.7` vs `133.1`）。
- **显存与内存峰值：** **20.81 GiB**（`21,312 MiB`，捕获后余 **1,123 MiB**；峰值功耗 **326–330 W**），主机内存峰值 **54.16 GiB**（零 swap，HTTP 冷启动 **14 s**）。可在 **64 GiB 内存**主机流畅运行；普通 11 GiB 2080 Ti 无法运行此路线。
- **解码专家缓存命中率：** 4 个 32K/128K 场景稳定达到 **93.03–94.66%**，DFlash2 代码接受率 **71.8–75.4%**（`3.07–3.62 tok/win`），文章 **58.8–59.8%**。
- **262K 满窗扩容与回收校验：** 在同一进程内验证 `短请求 → 258,266 token 大海捞针 → 短请求`：KV 从 `16,384`（`0.20 GiB`）弹性扩至 `262,144` 单元（`2.58 GiB`，槽位 `5,362 → 4,596`，让出 766 槽位），以 **3,089.9 tok/s PP / 68.7 tok/s TG** 准确召回 **`ORBIT-9421`**，峰值 **20.81 GiB 显存 / 54.09 GiB 内存**，随后自动回收至 `8,192` 单元并回填全部 766 个专家槽位。
- **跨重启前缀复用（`STRATA_SESSION_VERIFY=1`）：** 通过 `--kv-grow` + `v2` 单阶段（`0:40`）跨重启逐字节校验：冷请求 `37,722` token（`10,469.4 ms`）→ 全新进程自动扩容至 `40,960` 单元（让出 76 槽位），等分周期分支复用 `18,859` token（`5,520.1 ms`），精确命中复用 `37,717` token（`30.5 ms`，输出逐字一致）。

## 快速启动

先在仓库根目录完成一次[共享部署与 Qwen4-35B-A3B 准备](../../README.zh-CN.md#部署)（包括 `bash build.sh --geometry q4_lite` 或 `--geometry all`），然后：

```bash
# 可选：复制默认配置模板并修改 GPU_DEVICES、PORT 等项
cp routes/qwen4-35b-sm75-1gpu-strata/config.env.example routes/qwen4-35b-sm75-1gpu-strata/config.env

# 使用根目录交互式菜单启动：
bash launcher.sh

# 或通过 CLI 直接启动：
bash launcher.sh --route qwen4-35b-sm75-1gpu-strata --gpu 0 --port 3894 --print-config
bash launcher.sh --route qwen4-35b-sm75-1gpu-strata --gpu 0 --port 3894
bash routes/qwen4-35b-sm75-1gpu-strata/serve.sh --gpu 2 --port 3894
```

**请以普通用户运行，不要使用 `sudo`。**

## 配置文件

所有配置位于 [`profiles/`](profiles/) 并继承 [`presets/qwen4-q8-sm75-base.json`](../../engines/strata/presets/qwen4-q8-sm75-base.json)：

| 配置 | 用途 |
| --- | --- |
| `q8-int8kv-256k-dflash2-sm75-1gpu-32k-persistent`（**默认**） | 单张 22 GiB SM75 显卡、`--prefill 32768`、弹性 `--kv-grow`、`STRATA_DF2_HEAD=native`、SM75 Q8_0 内核、持久 `v2` 前缀。 |
| `q8-int8kv-256k-dflash2-sm75-1gpu-32k` | 相同的单卡 32K + `--kv-grow` + 原生 DF2 输出头路线，但不启用自动磁盘前缀快照。 |
