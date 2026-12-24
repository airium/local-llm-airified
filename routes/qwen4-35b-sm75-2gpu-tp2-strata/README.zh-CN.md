# 路线：`qwen4-35b-sm75-2gpu-tp2-strata`

[English](README.md) · [简体中文](README.zh-CN.md) · [仓库总览](../../README.zh-CN.md)

面向 **Qwen4-35B-A3B**（`Q8_0`，40 层主干）的旗舰单请求部署方案，运行在 **两张 NVLink 互联的 22 GiB RTX 2080 Ti（SM75）** 上，启用张量并行（`--tp 2`）、**100% 显存驻留专家（`5,120 + 5,120 = 10,240`）**、零 doorbell 全驻留 CUDA Graph、完整 256K INT8 KV 上下文、RadixArk `Q4_0-selq4` DFlash2 推测解码、CPU/GPU 视觉输入与可跨重启的自动 `v2` 前缀复用。

## 目标配置

| 组件 | 默认值 |
| --- | --- |
| 目标模型 | [Unsloth Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)，**Q8_0**（由 `qwen4_split_gguf.py` 从分片 1 切出 40 层主干 + 分片 2 作为 `--ple-gguf`，启用原生稠密 GGUF arena） |
| 引擎几何构建 | `build/strata/sm75-q4lite/strata`（通过 `bash build.sh --geometry q4_lite` 或 `--geometry all` 编译 `-DSTRATA_GEOMETRY=q4_lite`） |
| 专家 | 40 层 × 256 个专家，每 token 路由 8 个；**双卡 100% 全驻留（`5,120 + 5,120 = 10,240` 个 Q8_0 槽位，逐层归属最大不均衡为 0）**——零 CPU 专家未命中 |
| KV 缓存 | **INT8**，全显存驻留 |
| 上下文 | **262,144 个单元**（引擎内部保留 8 个），含文本输入、图像输入与输出 |
| 推测解码 | **RadixArk DFlash2** `q4_0-selq4`（`213 MiB`，`tap=block-input`），`--spec 6`、`--draft-conf 0.35`、`--spec-min-p 0.5` *（Inco `q4_0-selq4` 在 `--draft-conf 0.45` 下追平）* |
| 并行方式 | 双卡 **NVLink 张量并行（`--tp 2`）** 覆盖全部 40 层，配合双卡切分输出头（`STRATA_PEER_HEAD_SPLIT=1`）与零 doorbell `tp_ar_on()` 快路径；**一次处理一个请求** |
| SM75 Q8_0 内核 | 原地打包 Q8_0 + `T≥2` INT8 TC 稠密投影（`STRATA_Q8_INPLACE=1`、`STRATA_DENSE_I8_TC=1`、`STRATA_DENSE_I8_TC_MIN_T=2`）、Turing `m8n8k16` INT8 TC 超连接（`STRATA_HC_Q8=1`、`STRATA_HC_Q8_TC=1`）、`STRATA_GU_NT512=1` |
| 预填充 | **16,384 token** 分块（`STRATA_PREFILL_RING=128`，预填充期间每卡临时借用 1,071 槽位 / 3.33 GiB） |
| 视觉 | F16 投影器支持 **CPU**（`VISION_MODE=cpu`，每图 1024 视觉 token）或 **GPU**（`VISION_MODE=gpu`，每图 4096 视觉 token） |
| 会话复用 | **自动持久前缀快照**（`v2` 多卡包 `tp2:0:40,0:40` + DFlash2 谱系），默认启用 |

## 性能

在空闲主机的 **双卡 22 GiB RTX 2080 Ti**（SM75、NVLink `NV2`、PCIe 3.0 x16、EPYC 7B13 NPS4、256 GiB DDR4-3200）上实测 Unsloth `Qwen4-35B-A3B` `Q8_0`：

| 方案 / 测试口径 | 32K 代码 | 128K 代码 | 32K 文章 | 128K 文章 |
| --- | ---: | ---: | ---: | ---: |
| **默认 TP2（原始 token，两次全新进程均值）** | **5,805.4 / 223.12** | **5,581.2 / 208.86** | **5,715.3 / 170.64** | **5,549.0 / 170.67** |
| **默认 TP2（`/v1/chat/completions` 客户端流式 C=1）** | **5,660 / 213.7** | **5,574 / 218.2** | **5,573 / 170.3** | **5,521 / 162.8** |
| *默认 TP2（`/v1/chat/completions`，引擎原生计数）* | *5,700 / 213.5* | *5,599 / 217.9* | *5,613 / 170.2* | *5,545 / 162.7* |
| 参考：`qwen4-35b-sm75-1gpu-strata`（单卡，原始 token 两次均值） | 3,544.7 / 177.30 | 3,336.1 / 156.86 | 3,412.7 / 129.46 | 3,320.1 / 125.77 |
| 参考：`qwen4-35b-sm75-dp-1gpu-strata`（双卡 `DP=2`，C=2 聚合） | 6,671 / 348.0 | 6,524 / 341.2 | 6,801 / 254.4 | 6,516 / 232.9 |

单元格为 **预填充 / 解码 token/s**，测试条件为 **32,768 或 131,072 冷输入 token + 1,024 自然输出 token**（贪心采样、正常 EOS、零前缀复用、不计预热）。在原始 token 矩阵中，DFlash2 代码平均接受率 **66.6–67.0%**（`3.02–3.19 tok/win`，`14.28–14.45 ms/win`），文章 **58.8%**（`2.16–2.25 tok/win`，`12.63–13.21 ms/win`）。

### 推测解码横向对比（`STRATA_FOLLOW_DIR` 同轨迹重放，4 场景均值）

在 GPU 2,3 上沿完全一致的 `4 × 1,024` 自然目标 token 轨迹对比不同作者、精度与模式（未注明时 `spec=6`）：

| 草稿模型 / 打包格式 | 体积 | 置信度 | 4 场景均值 TG | 说明 |
| --- | ---: | ---: | ---: | --- |
| **RadixArk DFlash2 `q4_0-selq4`** *（默认）* | **213 MiB** | `0.35` | **193.4 tok/s** | 性能持平 `q4_0-bf16sel`（`193.9`，387 MiB）且省 174 MiB 显存；较无草稿 **+64.2%** |
| Inco DFlash2 `q4_0-selq4` | 213 MiB | `0.45` | **193.9 tok/s** | 需更高置信度校准（`0.45` 对比 RadixArk `0.35`；在 `0.35` 时为 `190.9`） |
| Unsloth GGUF DFlash2 `q4_0-selq4` | 213 MiB | `0.40` | **193.5 tok/s** | 由 Unsloth Q4_K_M DFlash2 GGUF 转换 |
| RadixArk DFlash2 `q8_0-selq4` | 341 MiB | `0.35` | 192.4 tok/s | 单步草稿略慢（`+0.25–0.50 ms/win`）且多占 128 MiB 显存 |
| 原生 MTP（`Q8_0` / `Q4_K`，`spec=5`） | 0.9–1.7 GiB | — | 169.9 tok/s | 较 DFlash2 慢 `-12.2%`（自然生成下 `spec=4` 最佳）；7 种 MTP 量化差异在 1% 内 |
| 无推测解码（`none`，`spec=2`） | 0 MiB | — | 117.8 tok/s | 无推测解码基线 |

*TP2 上务必保留 `STRATA_PEER_HEAD_SPLIT=1`：* 若关闭双卡切分头以改用 `STRATA_DF2_HEAD=native`，同轨迹 TP2 解码会从 `195.2` 降至 `184.4 tok/s`（`-10.8 tok/s`）。

### 实测资源预算

- **纯文本推理峰值：** 每张卡 **20.37 / 19.81 GiB**（CUDA Graph 捕获后余 **1,771 MiB**），主机内存峰值 **55.38 GiB**（零 swap），双卡合计峰值功耗 **576 W**，HTTP 冷启动 **15 s**。
- **视觉推理峰值（`VISION_MODE=cpu` / `gpu`）：** CPU F16（1024 视觉 token）峰值 **20.34 / 19.79 GiB 显存**、**55.64 GiB 内存**；GPU F16（4096 视觉 token）峰值 **20.76 / 20.76 GiB 显存**、**55.09 GiB 内存**。
- **实用主机内存预算：** 最低 **64 GiB**（配合持久前缀与系统页缓存推荐 128 GiB）。普通 11 GiB 2080 Ti 无法运行此路线。

### 选择 `MAX_CONTEXT`（实测显存与全驻留拐点）

Qwen4-35B-A3B 原生支持最高 `1,048,576` token（`qwen4exp.context_length`），本路线默认保持 **`262,144`（256K）**，可通过 `config.env` 中的 `MAX_CONTEXT` 或命令行 `--max-context <N>` 按需调整。双卡 22 GiB 2080 Ti（`--tp 2`、`--kv int8`）实测拐点如下：

| `MAX_CONTEXT` | 显存预留 | 专家槽位（GPU 0 + GPU 1） | 100% 驻留 / 零 Doorbell？ | 说明 |
| --- | ---: | --- | :---: | --- |
| **`262144`（256K，默认）** | `auto`（`256` / `700`） | **`5,120 + 5,120 = 10,240`** | **是**（不均衡 `0`） | 余量最充裕；即使启用 4096-token `VISION_MODE=gpu` 仍 100% 驻留（将 `VISION_CUDA_DEVICE` 放在副卡且预留 `256–300 MiB` 可达成 `5,120+5,120` 零不均衡） |
| **`327680`（320K）** | `700`（桌面）或 `256` | **`5,120 + 5,120 = 10,240`** | **是**（不均衡 `0`） | 即使在 `700 MiB` 预留下仍保持完全对称全驻留（>16K 预填充期余 `734 / 1,298 MiB`） |
| `360448`（352K） | `700` | `5,053 + 5,187 = 10,240` | **是**（不均衡 `12`） | `700 MiB` 预留下 100% 驻留的精确上限（`368K` 起少 1 个专家） |
| **`393216`（384K）** | `auto`（`256`） | **`5,120 + 5,120 = 10,240`** | **是**（不均衡 `0`） | 独享显卡下 100% 驻留 + 零 Doorbell 上限（CPU/关闭视觉，>16K 预填充余 `306 / 870 MiB`；`300 MiB` 预留时为 `5,111+5,129`）；若启用 GPU 视觉不崩溃，但会退回 `9,976/10,240` 槽位 |
| `524288`（512K） | `700` / `256` | `9,636–9,850 / 10,240` | **否** | 可正常启动运行，但冷专家会换出至内存并退出零 Doorbell 图路径 |

## 快速启动

先在仓库根目录完成一次[共享部署与 Qwen4-35B-A3B 准备](../../README.zh-CN.md#部署)（包括 `bash build.sh --geometry q4_lite` 或 `--geometry all`），然后：

```bash
# 可选：复制默认配置模板并修改 GPU_DEVICES、PORT 等项
cp routes/qwen4-35b-sm75-2gpu-tp2-strata/config.env.example routes/qwen4-35b-sm75-2gpu-tp2-strata/config.env

# 使用根目录交互式菜单启动：
bash launcher.sh

# 或通过 CLI 直接启动：
bash launcher.sh --route qwen4-35b-sm75-2gpu-tp2-strata --print-config
bash launcher.sh --route qwen4-35b-sm75-2gpu-tp2-strata --gpu 2,3
bash routes/qwen4-35b-sm75-2gpu-tp2-strata/serve.sh --vision gpu
```

**请以普通用户运行，不要使用 `sudo`。**

## 配置文件

所有配置位于 [`profiles/`](profiles/) 并继承 [`presets/qwen4-q8-sm75-base.json`](../../engines/strata/presets/qwen4-q8-sm75-base.json)：

| 配置 | 用途 |
| --- | --- |
| `q8-int8kv-256k-dflash2-sm75-tp2-16k-persistent`（**默认**） | 双卡 NVLink `--tp 2`、100% 驻留 Q8_0 专家、16K 预填充、切分输出头、RadixArk `q4_0-selq4` DFlash2、持久 `v2` 多卡前缀。 |
| `q8-int8kv-256k-dflash2-sm75-tp2-16k` | 相同的 NVLink TP2 路线，但不启用自动磁盘前缀快照。 |

## 验证记录

在参考主机（`2× RTX 2080 Ti 22 GiB` NVLink `NV2`、EPYC 7B13 NPS4、256 GiB DDR4-3200）全部通过：

- **强制教师 Logit 一致性（原生基线对比 SM75 Q8_0 优化栈）：** 4K Top-1 一致率 `100.00%`（`0` 偏差），32K `96.88%`（`agree_q8=97.85%`，`0` 次偏差 `>1.0`），128K `94.14%`（`0` 次偏差 `>1.0`）。
- **256K 满窗大海捞针：** `258,266` 冷输入 token（`5,267.7 tok/s` PP、`161.0 tok/s` TG）准确召回 **`ORBIT-9421`**；峰值 **20.36 / 19.81 GiB 显存**、**55.04 GiB 内存**、零 swap。
- **跨重启前缀复用（`STRATA_SESSION_VERIFY=1`）：** 全新进程恢复通过双卡逐字节校验（`stage=0 layers=0:40`、`stage=1 layers=0:40`）；冷请求 `23,625` token（`4,223.9 ms`）→ 分支复用 `cached=16,384`（`1,445.5 ms`）→ 精确命中 `cached=23,620`（`27.2 ms`，输出逐字一致）。
- **视觉输入：** CPU `mmproj-F16.gguf`（1024 token，`215.6 tok/s`）、GPU `mmproj-F16.gguf`（4096 token，`210.5 tok/s`）与 CPU `mmproj-BF16.gguf`（1024 token，`188.7 tok/s`）均准确识别 `ORBIT 7319`。

## 故障排查

- **缺少 `build/strata/sm75-q4lite/strata`：** 执行一次 `bash build.sh --geometry q4_lite`（或 `bash build.sh --geometry all` 同时编译 `flash_next` 与 `q4_lite`）。
- **正常启动日志标记：** `--tp 2 CUDA1 expert cache 5120 slots ... combined top-10240 contiguous hot experts resident (max per-layer owner imbalance 0)`、`STRATA_HC_Q8=1`、`STRATA_Q8_INPLACE=1` 及 `STRATA_PEER_HEAD_SPLIT=1`。
- **改用 Inco DFlash2 替代 RadixArk：** 将 `DRAFT_PACK` 指向 Inco `q4_0-selq4.pack`，并在自定义配置中将 `draft_conf` 提高至 `0.45`。
- 通用故障排查（`sudo`、内存预算、`numad`）见[仓库 README](../../README.zh-CN.md#故障排查)。
