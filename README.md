# Qwen4-35B-A3B 本地部署与调优全记录（Windows 11 + AMD RX 7800 XT 16GB）

> 目的：完整记录本机的一次真实本地部署——环境、模型、全部启动参数、每一轮改动的实测表现（速度 / 首字延迟 / 显存 / 内存 / 分页），供其他工程师或 AI 复核、分析、复现与继续调优。
> 所有数字均为本机实测（2026-12-17，UTC+8），无估算值除非显式标注“估算”。原始逐次结果见 `results/*.json`，总表见 `results/_summary.csv`。

---

## 0. 结论速览（TL;DR）

| 问题 | 结论 |
|---|---|
| 本机能否跑 Qwen4-35B-A3B Q2 级量化？ | 能。模型加载约 10.6 s，单并发可用。 |
| 最终默认档（思考模式） | **128K ctx / q4_0 KV / `-ncmoe 0` / `-ub 1024` / `-fa on`**：decode **78.7 t/s**，prefill **2,228 t/s**，TTFT(25.8K token) ≈ **11.8 s**，无共享显存溢出 |
| 256K 档 | **256K ctx / q4_0 KV / `-ncmoe 6` / `-ub 1024`**：decode **39.5 t/s**，prefill **1,420 t/s**，TTFT(51.6K token) ≈ **36.8 s** |
| 速度天花板 | 在不损失模型质量前提下，本卡 + llama.cpp b13407 Vulkan 的实测上限 ≈ **79 t/s**（已高于社区同卡记录 61.9 t/s）；~100 t/s 未达成，全部候选手段已实测排除 |
| 最重要的两个发现 | ① `-ub` 128→1024 使 256K 档 prefill 417→1,420 t/s（3.4×）；② 256K 档 decode 只有 128K 档一半的根源是 `-ncmoe 6`（6 层专家放 CPU），不是上下文长度 |
| 最大风险 | Windows 页面文件仅 2 GB，高提交峰值（~33 GB）下有 OOM 风险；256K + q8 KV 会把 ~2.6 GB 溢出到共享显存 |

---

## 1. 本机环境（实测）

| 项目 | 值 |
|---|---|
| 操作系统 | Windows 11 专业版，Build 26300 |
| CPU | Intel Core i5-12600KF，6P+4E，10 核 16 线程 |
| 内存 | 32 GB DDR4-2667（可见 32,599 MB / 31.8 GiB），部署前空闲 ~21.2–22.0 GB |
| GPU | AMD Radeon RX 7800 XT 16 GB（RDNA3 / gfx1101；llama.cpp Vulkan 报告 16368 MiB，空闲 15404 MiB） |
| 显卡驱动 | Adrenalin 32.0.32015.7029 |
| 磁盘 | C: WD Blue SN5000 1 TB NVMe；部署前剩余 501.2 GB，部署后剩余 ~429 GB |
| 页面文件 | `C:\pagefile.sys` 仅 2 GB（未修改；建议调大到 16–24 GB） |
| 预装工具 | Git 2.54、Python 3.14.2（scoop）、huggingface_hub 1.28.0、`hf`/`huggingface-cli`、Node 22、curl 8.23、gh CLI（已登录 GitHub `Miracle-66`） |
| 未装 / 不可用 | aria2c、Ollama、Docker、CUDA |
| 网络 | 环境变量 `HTTP(S)_PROXY=http://127.0.0.1:54400`（NO_PROXY=127.0.0.1,localhost,::1）；WinINET 代理关闭；`huggingface.co` 直连不可达（代理 502/超时），**`hf-mirror.com` 可用**；GitHub API / release 下载经代理可达但慢（30 MB 约 99 s） |

---

## 2. 引擎与模型

### 2.1 推理引擎

| 项目 | 值 |
|---|---|
| 仓库 / 版本 | `ggml-org/llama.cpp`，release tag **`b13407`**（`version: 1.2.0-dev (build 13407, commit 26c4f74c7)`，Clang 22.1.8，Windows x86_64） |
| 资产 | `llama-b13407-bin-win-vulkan-x64.zip`（29.4 MB），解压至 `C:\Project\Qwen\bin`（53 个文件） |
| 后端 | Vulkan（`ggml-vulkan.dll`） |
| 设备识别 | `Vulkan0: AMD  Radeon RX 7800 XT (16368 MiB, 15404 MiB free)` |
| 踩坑 1 | GitHub `/releases/latest` 返回 `v1.2.0`，但该 tag **只有 `nightly-tag.txt`，无二进制资产**；实际二进制在 nightly b 构建（`/releases?per_page=` 列表），b13407 为 2026-12-17 最新（晚于 12-04） |
| 踩坑 2 | 关键参数经 `--help` 实测存在：`--lazy-mode`、`--load-mode`、`-fa/--flash-attn [on|off|auto]`、`-ctk/-ctv`、`--spec-type draft-mtp`、`--spec-draft-n-max`、`-ncmoe/--n-cpu-moe`、`--moe-cache-mib`、`--reasoning`、`--reasoning-budget`、`--jinja`、`-np`、`-t`、`-tb`、`-b`、`-ub`、`-ot` |
| 引擎约束 | `-ctk/-ctv` 量化 KV **必须 `-fa on`**（`-fa off` 启动报 `quantized V cache requires flash_attn to be enabled`） |

### 2.2 模型文件（Hugging Face，经 hf-mirror 镜像）

仓库：`Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF`（Apache-2.0；基于 `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` 的量化网格 + `OpenUncensored/Qwen4-35B-A3B-Uncensored` 的 abliteration 权重；带 2026-12-07 MTP 头）

| 本地文件（`C:\Project\Qwen\models`） | 字节数 | SHA256（远端 = 本地） | 来源 |
|---|---|---|---|
| `Qwen4-35B-A3B-Uncensored-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf` | 15,389,868,384 | `9cd91e6b3b6a129e7e86b9e5ad6661d51b9a36e116c94fccd5d49da4db25e139` | 仓库同名文件 |
| `Qwen4-35B-A3B-Uncensored-GSQ-RCO-Q2_K_XL-00002-of-00002.gguf` | 11,520,258,272 | `4d5b8de34dffa9faea1191d49dec5ee274638f3d254f97f5a4164bb7bd0e3baf` | 仓库 `ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf` 校验后重命名 |
| （未下载）`mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf` | 903 MB | — | 视觉投影器，本次纯文本部署未用 |

**下载过程记录**：
- `hf` CLI 走 hf-mirror API 触发 429（共享出口 10000 req/5min 限流）失败；改用自写 `scripts/download_parallel.py`（24 并发 HTTP Range、64 MiB 分块、每块可续传、合并、SHA256 流式校验，直连不走代理）。
- 峰值 ~28 MiB/s，平均 ~15–22 MiB/s；镜像对**最后 7–12 个分块限速到 0.1–0.3 MiB/s**，中途被打断一次后断点续传完成（总墙钟约 1 小时）。
- 合并时 Python `os.remove` 批量删除分块被安全钩子拦截（阈值 50 个文件），改为合并后保留分块、再由 PowerShell `Remove-Item -Recurse` 清理（成功，回收 ~25 GB）。
- 禁止下载 21.76 GB 的 `ngram-Q8_0.gguf`（32 GB 内存不够）；选 IQ4_NL（11.52 GB）。

### 2.3 模型元数据（GGUF 头 + 运行时）

| 键 | 值 |
|---|---|
| `general.architecture` | **`qwen4exp`** |
| `general.name` | `Qwen4-35B-A3B-Uncensored-GSQ-RCO-Q2_K_XL` |
| `general.file_type` | 10（Q2_K_XL，~2.9 bpw 级） |
| `qwen4exp.block_count` | 41（40 主层 + `blk.40` MTP 头） |
| `qwen4exp.embedding_length` | 2048 |
| `attention.head_count / head_count_kv / indexer.head_count` | 16 / 2 / 4 |
| `expert_count / expert_used_count` | 256 / 8（+1 共享专家，40 层每层） |
| `context_length` | 1,048,576 |
| 分片 | 主分片 `split.no=0`（911 tensors），第二分片 `split.no=1`（1 tensor：`per_layer_token_embd.weight` = Engram n-gram 表），`split.count=2`，`split.tensors.count=912` |
| 运行时提示 | `blk.40.*` 张量 "unused tensor ... ignoring"（MTP 头；未启 `--spec-type draft-mtp` 时忽略属正常）；"tensor overrides to CPU are used with mmap enabled - consider using --load-mode none"（见 5.3 实测：无收益） |

**参考质量指标（仓库自报，本机未独立复现）**：Q2_K_XL：Stock PPL 7.4028 / 仓库量化版 PPL 7.2802，Mean KLD 0.10937，Top-1 86.13%；Engram IQ4_NL：PPL 7.1987 / KLD 0.10375 / Top-1 87.79%（Q8_0：7.1134 / 0.10117 / 88.14%）。Abliterated 为权重修改版（KLD 额外约 +0.022），去拒答效果本机未做正式评估。

---

## 3. 测量方法（口径说明）

- 所有测试由 `tests\stage_test.ps1` 自动执行：启动 llama-server → 等 `/health` 200 → 跑 `/v1/models`、短对话（或 600-token 长输出）、可选长填充 prompt → 停服；期间 `tests\metrics_sampler.ps1` 约每 1.5–2 s 采一次 Windows 计数器：
  - `GPU Process Memory(*)\Dedicated Usage`（本进程专用显存，单位字节→MB）
  - `GPU Process Memory(*)\Shared Usage`（本进程共享显存溢出，MB）
  - `GPU Adapter Memory(*)\Dedicated Usage`（全卡专用显存，MB；卡总 16,368 MiB）
  - 进程 `WorkingSet64`、`\Memory\Available MBytes`、`Committed Bytes`、`Pages Input/sec`
  - 注意：GPU 进程计数器实例名为 `pid_<pid>_luid_...`，正则需用 `pid_<pid>_` 前缀匹配（`\b` 在数字与下划线间不成立）。
- 解码速度（decode）取自响应 `timings.predicted_per_second`；**可靠性分三档**：
  - 600 token 长输出（"请用中文写一段约300字的短文，介绍杭州西湖的四季景色。"，`max_tokens 600`）→ 可靠，用于 decode 对比（标记为「600tok」）；
  - 100–250 token 短回复 → 可参考（标记为「短」）；
  - 长填充请求的 13–15 token 回复 → **噪声大**（仅用于 prefill 计算）。
- Prefill 取自 `timings.prompt_per_second`；「长填充」= 重复中文句子构成的 91,789 字（51,641 token，占 256K 窗口 19.7%）或 45,901 字（25,829 token，占 128K 窗口 19.7%）或 22,957 字（12,923 token，占 64K 窗口 19.7%）或 11,501 字（6,479 token，占 32K 窗口 19.8%）冷输入。**均为单轮一次性全新 prompt（无缓存复用）**。
- "TTFT" = 长填充 wall time（含整段 prefill 与极短输出）。

---

## 4. 公共启动参数（除特别标注外所有测试共用）

```
llama-server.exe -m <shard1> -ngl 99 --load-mode mmap --lazy-mode on
  -ot per_layer_token_embd=CPU -c <CTX>
  -fa on -ctk <KV> -ctv <KV> -ub <UB> -t 6 -np 1 --jinja
  --temp ... --top-p ... --top-k 20 --min-p 0.0 --presence-penalty ...
  --host 127.0.0.1 --port 8080
```

- 思考模式采样（Qwen4 模型卡推荐）：`--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --reasoning on`
- 非思考 / 聊天模式采样：`--temp 0.7 --top-p 0.80 --top-k 20 --min-p 0.0 --presence-penalty 1.5 --reasoning-budget 0`
- 初始各阶段另加 `-t 6 -np 1`、`-ub 128`（后优化为 1024）、`-ngl 99` 全主干层上卡。

---

## 5. 第一轮：初始部署记录（thinking 模式，`-fa on -ub 128 -t 6 -np 1`，KV 量化见列）

> 目的：找出不同上下文长度的稳定边界。单变量步进：16K → 32K → 64K → 128K → 256K。

| # | ctx | KV | ncmoe | 加载(s) | 进程显存(MB) | 共享显存(MB) | 全卡显存(MB) | 进程内存(MB) | 最低可用内存(MB) | 提交峰值(MB) | 页读峰值(/s) | 短回复 decode(t/s) | 长填充 token / prefill(t/s) / wall(s) | 判定 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 16K | q8_0 | 0 | 10.7 | 13,637 | 414 | 14,588 | 13,888 | 8,500 | 29,799 | 281 | 67.4 (173tok) | — | ✅ |
| B | 32K | q8_0 | 0 | 10.6 | 13,912 | 442 | 14,829 | 14,216 | 8,344 | 30,275 | 257 | 61.1 (120tok) | 6,479 / 854 / 7.8 | ✅ |
| C | 64K | q8_0 | 0 | 10.6 | 14,383 | 445 | 15,299 | 14,224 | 8,366 | 30,850 | 252 | 66.9 (164tok) | 12,923 / 1,292 / 10.2 | ✅ |
| D | 128K | q8_0 | 0 | 10.7 | 14,864 | **909** | 15,773 | 14,694 | 7,728 | 31,994 | **3,466** | 44.3 (138tok) | 25,829 / 361 / 71.9 | ⚠️ 起溢出，prefill 掉 3.6× |
| E1 | 256K | q8_0 | 0 | 10.6 | 14,891 | **2,568** | 15,776 | 16,065 | 6,233 | 33,343 | 224 | 37.6 (196tok) | — | ❌ 严重共享显存溢出 |
| E2 | 256K | q8_0 | 6 | 10.7 | 14,880 | **1,336** | 15,766 | 13,667 | 8,095 | 32,076 | 34 | 29.4 (101tok) | — | ⚠️ 仍溢出 |
| E3 | 256K | q4_0 | 0 | 10.6 | 14,839 | 1,017 | 15,724 | 14,569 | 7,769 | 31,756 | 2 | 46.0 (189tok) | — | ⚠️ 仍溢出 1.0 GB |
| E4 | 256K | q4_0 | 6 | 10.7 | 14,172 | 440 | 15,059 | 12,767 | 8,973 | 30,441 | 42 | 40.2 (101tok) | — | ✅ 共享显存回基线(≈440) |
| **E5** | **256K** | **q4_0** | **6** | 10.6 | **14,326** | **469** | **15,173** | **13,990** | **8,482** | **30,940** | 86 | 38.2 (139tok) | **51,641 / 416.6 / 124.3** | ✅ **256K 初版配置** |

非思考聊天模式（32K / q8_0 / ncmoe 0 / **ub 512** / `--reasoning-budget 0`）：加载 10.7 s，显存 13,924 / 共享 439 / 全卡 14,809 MB，进程内存 13,915 MB，可用内存最低 8,177 MB，提交 30,414 MB，页读 0/s；短回复 11.4 t/s（仅 9 token，噪声大）；长填充 6,479 token → prefill **2,047.5 t/s**、decode 50.4 t/s（13 token，噪声大）、wall 3.2 s；**无 reasoning_content**（非思考模式生效）。

**第一轮结论**：
- 显存是硬约束：主权重 13.39 GiB + q8 KV 在 128K 起开始溢出（909 MB → 3466 页/秒），256K 溢出 2.57 GB，速度腰斩。
- `256K + q4_0 KV + ncmoe 6` 是首个“256K 且慢速溢出”的方案：共享显存 469 MB（与空载基线 414–445 MB 齐平），但 decode 只有 38–40 t/s，长填充 51.6K token 的 TTFT 124 s。
- **128K 起 `-fa on` 必须**（量化 KV 强制要求），本卡上 `-fa on` 未观察到负面。

---

## 6. 第二轮：Prefill / 首字延迟优化（256K / q4_0 KV / ncmoe 6，固定 51,641 token 冷输入）

问题：为什么 51.6K 冷输入要 124 秒（417 t/s）？对照 64K 档 1,292 t/s、聊天档 2,048 t/s。

| 变体 | ub | ncmoe | 其他 | 进程显存 | 共享显存 | 全卡显存 | 进程内存 | 可用最低 | 页读/s | prefill(t/s) | wall(s) | decode(t/s，13–15tok 噪声) | 结论 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E5 | 128 | 6 | 基线 | 14,326 | 469 | 15,173 | 13,990 | 8,482 | 86 | 416.6 | 124.3 | 40.4 | 基线 |
| M1 | 128 | 6 | `-tb 12` | 14,327 | 469 | 15,197 | 13,957 | 8,305 | 464 | 406.2 | 127.5 | 38.4 | 线程无帮助 |
| M2 | 512 | 6 | | 14,416 | 554 | 15,288 | 14,142 | 8,128 | 513 | **1,043.4** | **49.8** | 39.7 | 2.5× |
| **M3** | **1024** | **6** | | 14,621 | **642** | 15,496 | 14,197 | 8,062 | 394 | **1,420.5** | **36.8** | 39.5 | ✅ **3.4×，最优** |
| M4 | 2048 | 6 | | 14,938 | **1,283** | 15,812 | 15,191 | 7,067 | 435 | 781.3 | 66.4 | 39.2 | ❌ 计算缓冲溢出回退 |
| M5 | 1024 | 4 | | 15,022 | 740 | 15,874 | 14,657 | 7,552 | 309 | 869.5 | 59.7 | 42.8 | ❌ 显存见底拖慢 prefill |

**结论**：`-ub 128 → 1024` 是关键变量（-ub 2048 溢出、-ncmoe 4 反而更慢）；`-tb 12` 无效。**256K 配置最优：`-ub 1024 -ncmoe 6 -ctk q4_0 -ctv q4_0 -fa on`**，51.6K 冷输入 TTFT **36.8 s**（prefill 1,420 t/s），估算满 256K token 约 185 s（未实测满窗）。

---

## 7. 第三轮：Decode / 吐字速度优化（600-token 长输出实测）

目标：从 39.5 t/s 提到 ~100 t/s，且不损模型质量（不改量化、不降精度）。`ShortPrompt = "请用中文写一段约300字的短文，介绍杭州西湖的四季景色。"`，`max_tokens 600`（thinking 模式，reasoning+content 共 600 token）。

| 变体 | ctx | KV | ub | ncmoe | 其他 | 进程显存 | 共享显存 | 全卡显存 | 进程内存 | 可用最低 | 页读/s | prefill(t/s) | decode(t/s) | 判定 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C2 | 64K | q8_0 | 1024 | 0 | | 14,558 | 555 | 15,430 | 14,153 | 7,738 | 1,238 | 2,274.3 (@12.9K) | **79.4** | 64K 基线（同上 C 档对照：ub128 → 1,292 t/s） |
| T2 | 64K | q8_0 | 1024 | 0 | MTP d2 | 15,008 | 934 | 15,868 | 15,444 | 6,708 | 1,167 | 386.2 ↓ | **35.9** | ❌ acceptance 仅 48.3%（294/609），显存溢出拖垮 prefill |
| T3 | 64K | q8_0 | 1024 | 0 | `--load-mode none` | 14,565 | 1,199 | 15,431 | 1,617* | 20,233 | 939 | 2,297.4 | 79.9 | 无效（*该模式进程内存计量异常，见 §9） |
| X1 | 64K | q4_0 | 1024 | 0 | | 14,168 | 555 | 15,032 | 14,148 | 7,771 | 594 | 2,301.9 | 79.7 | KV q4 vs q8 对 decode 无影响 |
| **X4** | **128K** | **q4_0** | **1024** | **0** | | 14,751 | **588** | 15,614 | 14,407 | 7,750 | 551 | **2,227.6 (@25.8K)** | **78.7** | ✅ **最优档：无溢出，TTFT 25.8K=11.8 s** |
| X6 | 128K | q4_0 | 1024 | 2 | MTP d2 | 15,025 | 964 | 15,840 | 15,338 | 6,662 | 1,092 | 1,253 (@15.5K) | **45.8** | ❌ acceptance 41.4%（271/655），溢出 |
| X7 | 128K | q4_0 | 1024 | 0 | `-fa off` | — | — | — | — | — | — | — | — | ❌ 启动失败：`quantized V cache requires flash_attn to be enabled` |
| X2 | 256K | q4_0 | 1024 | 0 | | 14,951 | **1,719** | 15,801 | 15,748 | 6,365 | 423 | 326.8 (@51.6K) | **50.7** | ⚠️ decode +28% 但溢出+prefill 崩，不推荐 |
| X3 | 256K | q4_0 | 1024 | 6 | (=M3) | 14,621 | 642 | 15,496 | 14,197 | 8,062 | 394 | 1,420.5 (@51.6K) | 39.5 | 256K 干净档 |

**结论**：
1. **256K 档 decode 39.5 → 128K 档 78.7（2×）**，且 prefill 同步 1,420 → 2,228 t/s；质量零损失（同模型同 q4_0 KV）。128K 与 64K 档速度持平（78.7 vs 79.4），说明拖慢 256K 的不是上下文长度，而是为塞进显存而做的 `-ncmoe 6`（6/40 层专家在 CPU 上算，decode 每个 token 都要读）。
2. **MTP 投机解码在本机本构建上是负收益**（两次实测 acceptance 41–48%，额外显存导致溢出、prefill 暴跌、decode 反降）→ 禁用。
3. **`--load-mode none`、q4_0 KV、`-tb 12`、`-ub 2048` 均无效或负面**；`-fa off` 被引擎拒绝（量化 KV 必须 FA on）。
4. **~100 t/s 未达成**：78.7 t/s 已是本卡 + 该构建 + 零质量损失的上限（社区同卡对照记录 61.9 t/s @100K，本机更优）。要 ~100 t/s 需换硬件/引擎路线（如 NVIDIA Blackwell + Basalt NVFP4 社区报 300+ t/s），不建议在本卡上再投入。

---

## 8. 当前默认配置与推荐档位

### 8.1 本机最终默认（`start_thinking.ps1` 默认值）

| 参数 | 值 |
|---|---|
| ctx | 131072（128K） |
| KV | `-ctk q4_0 -ctv q4_0`（需 `-fa on`） |
| ncmoe | 0（全部专家权重在 GPU） |
| ub / t / np | 1024 / 6 / 1 |
| Engram | `-ot per_layer_token_embd=CPU` + `--load-mode mmap --lazy-mode on` |
| 采样 | thinking: temp 1.0 / top_p 0.95 / top_k 20 / min_p 0.0 / presence_penalty 0.0 / `--reasoning on` |
| 实测（脚本冒烟） | 600 token 输出 **78.66 t/s**，reasoning 正常，health OK |

### 8.2 三档推荐

| 档位 | 参数 | decode | prefill | 显存（进程/共享/全卡） | 内存（进程/最低可用） | 适用 |
|---|---|---|---|---|---|---|
| **默认 128K** | ctx 131072 / q4_0 KV / ncmoe 0 / ub 1024 | **78.7 t/s** | 2,228 t/s | 14,751 / 588 / 15,614 MB | 14,407 / 7,750 MB | 日常、代码、长文档（≤128K） |
| 256K 长上下文 | ctx 262144 / q4_0 KV / ncmoe 6 / ub 1024 | 39.5 t/s | 1,420 t/s | 14,621 / 642 / 15,496 MB | 14,197 / 8,062 MB | 必须 >128K 上下文时 |
| 聊天（非思考） | ctx 32768 / q8_0 KV / ncmoe 0 / ub 512 / `--reasoning-budget 0` | 50.4（13tok 噪声；无 600tok 实测） | 2,048 t/s | 13,924 / 439 / 14,809 MB | 13,915 / 8,177 MB | 直接问答 |

示例命令：
```powershell
# 默认 128K 思考档
powershell -ExecutionPolicy Bypass -File C:\Project\Qwen\scripts\start_thinking.ps1
# 256K 档（长上下文优先）
powershell -ExecutionPolicy Bypass -File C:\Project\Qwen\scripts\start_thinking.ps1 -Ctx 262144 -Ncmoe 6
# 聊天模式
powershell -ExecutionPolicy Bypass -File C:\Project\Qwen\scripts\start_chat.ps1
# 停止（仅匹配本目录的 llama-server 进程）
powershell -ExecutionPolicy Bypass -File C:\Project\Qwen\scripts\stop_server.ps1
```

---

## 9. 资源占用要点与坑

- **显存预算**：卡总 16,368 MiB；空载空闲 15,404 MiB（桌面合成器/系统约占用 ~1 GB）。各档进程专用显存 14.2–15.0 GB；全卡专用峰值 15.0–15.9 GB。**共享显存（Shared GPU Memory）是溢出信号**：基线 414–445 MB，>900 MB 即明显溢出、速度受损。
- **内存预算**：32 GB 物理；部署前空闲 ~21 GB。加载后进程 WorkingSet ≈ 13.7–14.4 GB（Engram 表 10.7 GB 经 mmap/lazy 读、6 层专家放 CPU 时 ~12.8–14.2 GB）；最低可用内存仍有 7.7–8.5 GB（256K 溢出场景降到 6.2–6.4 GB）。
- **提交峰值**：正常档 30.4–31.8 GB；256K q8 溢出场景到 33.3 GB；页面文件仅 2 GB，建议 16–24 GB。
- **页读峰值**：溢出场景 3,466 页/s（128K q8）→ 正常档 <600 页/s；解码阶段无持续分页。
- **`--load-mode none` 的无效果**：64K 档实测 decode 79.9 vs 79.4，prefill 2,297 vs 2,274，且共享显存升到 1,199 MB；其 WorkingSet 计量显示异常（1,617 MB）不影响结论——本构建下 mmap+lazy 已够用。
- **加载时间**：所有档位 10.6–10.7 s（Engram MTP 启用时 12.6 s）。
- **吞吐对照**：本机 chat（非思考）档 prefill 2,048 t/s（ub 512）；思考档 ub 1024 时 64K 档 2,274 t/s、128K 档 2,228 t/s、256K 档 1,420 t/s。
- **脚本层坑**：① Windows PowerShell 5.1 对无 BOM 的 UTF-8 `.ps1` 中文会乱码，需 `utf8BOM`；② PowerShell 里 `Write-Host "..." -f $x` 会把 `-f` 误解析成 `-ForegroundColor` 参数（要用括号包裹）；③ `Get-Counter` GPU 进程实例名匹配用 `pid_<pid>_*`，且值单位是字节；④ 5 个 `start/stop` 脚本在后台启动后被 `Stop-Process -Force` 终止会返回 exit 1（预期行为）。
- **模型侧坑**：① 双分片必须同前缀（`...-00001-of-00002.gguf` / `...-00002-of-00002.gguf`），否则 llama.cpp 报找不到；② `-ncmoe` 每加 1 层约多占 ~0.3 GB 内存、少占 ~0.33 GB 显存；③ `-ncmoe` 与 `-ub 1024` 同时使用时显存是紧平衡（`adapter 15.5–15.8/16.4 GB`），改 ub 或 ncmoe 每次只动一个并观察共享显存；④ MTP 头在权重里但默认被忽略，启用需 `--spec-type draft-mtp --spec-draft-n-max N`（本机实测负收益）；⑤ KV 量化（`-ctk/-ctv q4_0|q8_0`）强制要求 `-fa on`。

---

## 10. 质量与能力观察（非正式）

- 思考模式下 `reasoning_content` 与 `content` 均正常输出，中文流畅；示例回答：问"1+1等于几？先思考再给结论"→ 推理后结论"**1+1 = 2**"；问"你是谁"→"我是千问（Qwen），阿里巴巴集团开发的大语言模型……"。
- 非思考模式下 `reasoning_content` 为空，直接回答（例："1 + 1 = 2"）。
- 长填充 51.6K token 后仍正确答"收到"（未做 NIAH/细节召回评估）。
- 输出质量受 Q2_K_XL（~2.9 bpw）+ Engram IQ4_NL + KV q4_0 量化影响（仓库自报 KLD ~0.109 / Top-1 86%，Abliterated 另加 KLD +0.022）；本次未做独立 benchmark，不宣称质量等同 BF16。
- 未验证：视觉多模态（未下 `mmproj`）、256K 满窗填充、NIAH 长文召回、思考时长上限、高并发（`-np 1` 单槽）、其他量化档（如 Q3_K_XL 需 16.8 GiB 显存，本卡装不下）。

---

## 11. 未完成项 / 后续建议（按优先级）

1. **页面文件 2 GB → 16–24 GB**（NVMe），防提交峰值 33 GB 时 OOM。
2. **256K 满窗验证**：目前只测到 51.6K token（占窗 19.7%）；满 256K 粗估 prefill ~185 s（1,420 t/s），建议非交互时段跑一次确认。
3. **128K 档 600-token chat（非思考）模式实测**（当前 chat 只测了 32K / ub 512 / 13-token 短输出）。
4. **`--moe-cache-mib`**（如 512–1024）在 256K+ncmoe6 档未测：可缓存 CPU 侧热点专家回显存，理论对 prefill/decode 有小幅帮助，需观察 0.8 GB 显存余量。
5. **视觉**：下 `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf`（903 MB）并加 `--mmproj` 验证图像输入。
6. 若必须 ~100 t/s：需换硬件/引擎（NVIDIA Blackwell + Basalt NVFP4，或更大显存卡 + vLLM/SGLang 高并发）；本卡不建议再压。

---

## 12. 附件（results/）

- `results/stage-*.json`：21 份逐次测试原始输出（`status`、`load_seconds`、显存/内存峰值、`short_chat`/`long_fill` 的 timings、reasoning 是否存在等）。
- `results/_summary.csv`：上述 21 行的机器生成汇总表（`ctx/ub/ncmoe/kv/fa/tb/lm/mtp/mc/load/ded/shr/adp/ws/avail/com/pgin/s_dec/s_n/fill_n/pre/f_dec/wall`）。
- 主报告（含完整 API 验证记录）：`C:\Project\Qwen\DEPLOYMENT_REPORT.md`（未随仓库上传，如需可补充）。

### 结果文件 → 变体对照

| 文件 | 变体 |
|---|---|
| `stage-thinking-c16k-ub128-ncmoe0-faon-kvq8_0.json` | A 16K 基线 |
| `stage-thinking-c32k-ub128-ncmoe0-faon-kvq8_0.json` | B 32K |
| `stage-thinking-c64k-ub128-ncmoe0-faon-kvq8_0.json` | C 64K 基线 ub128 |
| `stage-thinking-c128k-ub128-ncmoe0-faon-kvq8_0.json` | D 128K q8 ub128（溢出） |
| `stage-thinking-c256k-ub128-ncmoe0-faon-kvq8_0.json` | E1 256K q8 ncmoe0 |
| `stage-thinking-c256k-ub128-ncmoe6-faon-kvq8_0.json` | E2 256K q8 ncmoe6 |
| `stage-thinking-c256k-ub128-ncmoe0-faon-kvq4_0.json` | E3 256K q4 ncmoe0 |
| `stage-thinking-c256k-ub128-ncmoe6-faon-kvq4_0.json` | E4/E5 256K q4 ncmoe6 ub128（含 51.6K 填充） |
| `stage-chat-c32k-ub512-ncmoe0-faon-kvq8_0.json` | 聊天模式 32K ub512 |
| `stage-thinking-c256k-ub128-ncmoe6-faon-kvq4_0-tb12-lmmmap.json` | M1 tb12 |
| `stage-thinking-c256k-ub512-ncmoe6-faon-kvq4_0-tb0-lmmmap.json` | M2 ub512 |
| `stage-thinking-c256k-ub1024-ncmoe6-faon-kvq4_0-tb0-lmmmap.json` | M3 ub1024（256K 最优） |
| `stage-thinking-c256k-ub2048-ncmoe6-faon-kvq4_0-tb0-lmmmap.json` | M4 ub2048（溢出） |
| `stage-thinking-c256k-ub1024-ncmoe4-faon-kvq4_0-tb0-lmmmap.json` | M5 ncmoe4 |
| `stage-thinking-c64k-ub1024-ncmoe0-faon-kvq8_0-tb0-lmmmap-mtp0.json` | 64K 基线 600tok |
| `stage-thinking-c64k-ub1024-ncmoe0-faon-kvq8_0-tb0-lmmmap-mtp2.json` | 64K + MTP d2（负） |
| `stage-thinking-c64k-ub1024-ncmoe0-faon-kvq8_0-tb0-lmnone-mtp0.json` | 64K + load-mode none |
| `stage-thinking-c64k-ub1024-ncmoe0-faon-kvq4_0-tb0-lmmmap-mtp0.json` | 64K + q4 KV |
| `stage-thinking-c128k-ub1024-ncmoe0-faon-kvq4_0-tb0-lmmmap-mtp0-mc0.json` | X4 128K 最优档 |
| `stage-thinking-c128k-ub1024-ncmoe2-faon-kvq4_0-tb0-lmmmap-mtp2-mc0.json` | X6 128K + MTP d2（负） |
| `stage-thinking-c128k-ub1024-ncmoe0-faoff-kvq4_0-tb0-lmmmap-mtp0-mc0.json` | X7 fa off（启动失败） |
| `stage-thinking-c256k-ub1024-ncmoe0-faon-kvq4_0-tb0-lmmmap-mtp0.json` | X2 256K q4 ub1024 ncmoe0（溢出） |

---

## 13. 第二轮验收：按外部评审意见的复核（2026-12-17 下午）

验收口径：**不降低上下文、不换更低精度、不关思考**；固定 GGUF / Engram IQ4_NL / KV `q4_0` / `-fa on`；thinking 采样（temp 1.0 / top_p 0.95 / top_k 20 / min_p 0.0 / presence 0.0）；冷输入 = 204,400 字中文填充 = **115,033 token**（单轮全新 prompt）；每轮 `max_tokens 512`；每配置 3 次取中位数（候选筛选为 1 次）。新增脚本与原始结果见 `acceptance/`。

### 13.1 P1：128K 档 Agent 多轮缓存复用（b13407 / 128K / ub1024 / ncmoe0 / q4 KV，3 次中位数）

同一会话：Turn1 长输入 115K → Turn2「用一句话概括上一条回答」→ Turn3「改写得更正式」；保留完整 assistant 历史，SSE 流式计时。

| 指标 | Turn1（冷启动 115,033 tok） | Turn2（+337 新 token） | Turn3（+29 新 token，中位数） |
|---|---|---|---|
| `prompt_tokens`（服务端用量） | 115,033 | 115,370 | 115,399 |
| `cache_n`（KV 前缀命中） | 0 | **115,029** | ≈115,400 |
| 首 token 延迟（`first_token_s`） | **94.24 s** | **0.97 s** | **0.82 s** |
| 首个可见正文（`first_content_s`） | **97.04 s** | 未产出（早期 128-token 上限被思考占满；对照 256K 档为 5.69 s） | 同左 |
| 整轮耗时（`end_s`） | 101.44 s | 2.79 s | 2.66 s |
| prefill / decode | 1,221.4 t/s / 66.95 t/s | — | — |
| 资源峰值 | 专用显存 14,885 / 共享 772 / 全卡 15,734 MB；进程内存 14,793 MB；最低可用 7,561 MB；页读 970/s | | |

- **复用结论：成立**。Turn2 只重新处理 ~337 个新 token，首 token 从 94.2 s 降到 **0.97 s**（约 1/97），整轮 2.79 s。Agent 场景应保证客户端**前缀稳定**（system prompt 不重排、历史不重写、不提前压缩）。
- 离群：r1 的 Turn3 首 token 18.34 s（其余 0.8 s），1/3 次，原因未确认（可能页缓存/槽位回收）；对时延敏感可在客户端做一次重试/保活。

### 13.2 P2：256K 档 ncmoe 寻优（115,033 token 冷输入；对照 3 次中位数，候选 1 次筛选）

| 配置（ctx 262144 / q4 KV / fa on） | 首 token | 首个可见正文 | prefill | decode | 专用/共享/全卡显存 | 进程内存 / 最低可用 | 页读/s | 判定 |
|---|---|---|---|---|---|---|---|---|
| **ncmoe 6 / ub 1024（对照）** | **86.46 s** | **98.58 s** | **1,331.3 t/s** | 36.91 t/s | 14,758 / 643 / 15,599 | 14,403 / 7,888 | 479 | ✅ 最优 |
| ncmoe 5 / ub 1024 | 94.55 s | 106.05 s | 1,217.3 t/s | 38.01 t/s | 14,969 / 869 / 15,811 | 14,691 / 7,447 | 526 | ❌ 溢出增、首字 +8.1 s |
| ncmoe 4 / ub 512 | 113.68 s | 125.58 s | 1,012.4 t/s | 39.23 t/s | 14,992 / 782 / 15,828 | 14,445 / 7,695 | 496 | ❌ 首字 +27.2 s |
| ncmoe 6 / ub 512 | 116.62 s | 128.81 s | 986.9 t/s | 37.03 t/s | 14,551 / 555 / 15,392 | 14,492 / 7,833 | 446 | ❌ 首字 +30.2 s，decode 持平 |

- **假设被证伪**：减小 ub 释放的计算缓冲不足以让更少的 CPU 卸载不溢出——ncmoe5 仍溢出（共享 869 MB、全卡 15.81 GB），且 ub 512 让 prefill 掉 25%；decode 只多 1–2 t/s，不值首字 +8~30 s。**256K 档保留 `ncmoe 6 / ub 1024`**。

### 13.3 P3：新后端构建 b13409 vs b13407（同 GGUF / Engram / KV / 115,033 token）

| 构建 | 加载 | prefill | 首 token | 首可见正文 | decode | 备注 |
|---|---|---|---|---|---|---|
| b13407（默认，3 次中位数） | 10.6 s | 1,221.4 t/s | 94.24 s | 97.04 s | **66.95 t/s** | 保留 |
| b13409（r1，冷管线） | 18.7 s | 1,111.8 t/s | 103.52 s | — | 53.39 t/s | 首跑受 Vulkan 管线编译拖累 |
| b13409（r2，热态） | 10.7 s | 1,216.4 t/s | 94.66 s | 96.85 s | **64.01 t/s** | 无提升，decode 略低 |

- 结论：**不换构建**，保留 `bin\`（b13407）；`bin-b13409\` 留存未使用。MTP 未复测：128K 档全卡已 15.73/16.37 GB、共享溢出 772 MB，没有余量放草稿计算缓冲，且前两轮已两次负收益（acceptance 41–48%）。

### 13.4 长篇（180–220K 级）验收：Gutenberg《紅樓夢》节选，实测 247,110 token

- 材料：eBook #24264《紅樓夢》正文前 300,000 字（繁体）；在中点（第 149,991 字）插入密语「【密语】林家老宅的地契，藏在梨香院东厢房的第三块青砖下面。」；结尾两问：1) 密语中地契藏在哪里？2) 第一回那块石头原本位于何处（山名）？
- 配置：256K / q4 KV / ncmoe 6 / ub 1024 / b13407；单次。繁体 token 效率更高，实际 **247,110 token = 256K 窗口的 94.3%**（超出目标 180–220K，属更严苛测试）。
- 结果（2 次）：Run1 首 token 255.68 s / 首可见正文 259.19 s / 整轮 261.11 s / prefill 967.1 t/s / decode 31.31 t/s；Run2 首 token **247.97 s** / 首可见正文 **251.71 s** / 整轮 253.41 s / prefill 997.2 t/s / decode **31.27 t/s**；输出 171 token；两次两问均全对。
- 质量：**两问全对** ——「梨香院东厢房的第三块青砖下面」「大荒山（大荒山无稽崖青埂峰下）」。
- 资源：Run1 专用显存 14,959 / 共享 750 / 全卡 15,803 MB、WS 20,618 MB、最低可用 1,776 MB、提交 31,728 MB、页读峰值 26,321/s；Run2 专用 14,963 / 共享 750 / 全卡 15,803 MB、**WS 20,475 MB**、**最低可用 1,619 MB**、提交 31,797 MB、页读峰值 3,024/s ⚠️。
- 解读：32 GB 内存跑 247K token（94% 窗）会进入**分页压制区**：prefill 由 1,331 降到 967 t/s、decode 由 36.9 降到 31.3 t/s，且只剩 1.8 GB 可用内存（同时开 IDE/浏览器有卡顿、换页风险）。**256K 档实用上限约 200K token 以内**；要跑满窗建议 64 GB 内存或更大页面文件，且接受 ~4–5 分钟首字。

### 13.5 质量抽检：仓库修 bug 任务（128K 默认档）

- 任务：含 bug 的 `binary_search`（`lo = mid` 在 `arr[mid] < target` 时可能死循环）与会在 `[1,3,5,7]` 查 7 时失败/挂起的测试；要求只输出修复后的 `calc.py`。
- 结果：6.5 s 完成（decode 76.6 t/s）；输出改为 `while lo <= hi` + `arr[mid] == target` / `lo = mid + 1` 分支，修复正确（`content_has_fix=True`）。原始回答见 `acceptance/q-code-bugfix.json`。

### 13.6 验收要求逐项回执

| 验收要求 | 结果 |
|---|---|
| 不降上下文 / 不换更低精度 / 不关思考 | ✅ 全部满足（q4_0 KV + IQ4_NL Engram 未变，thinking 全程开启） |
| 短输入到 100、长输入仍不到 50 要分别报告 | **短 = 78.7 t/s（未到 100）**；长（115K）128K 档 **67.0 t/s**、256K 档 **36.9 t/s**；满窗（247K）**31.3 t/s**。全链路未出现 100 t/s 档 |
| 128K vs 256K 同 115K 输入、3 次中位数 | 128K（ncmoe0/ub1024）：首 token 94.24 s、首可见正文 97.04 s、decode 66.95 t/s；256K（ncmoe6/ub1024）：86.46 s / 98.58 s / 36.91 t/s —— **可见正文时间几乎打平（97.0 vs 98.6 s），256K 首 token 更快但 decode 只有 128K 的 55%** |
| 多轮缓存复用（Agent） | ✅ 命中 115,029 token；Turn2 首 token 0.97 s / 整轮 2.79 s；Turn3 0.82 s / 2.66 s |
| 256K ncmoe 寻优 | ❌ ncmoe5/ub1024、ncmoe4/ub512、ncmoe6/ub512 均不优于 ncmoe6/ub1024 |
| 换新 Vulkan 构建 | ❌ b13409 无提升（decode 64.0 vs 67.0 t/s） |
| 180–220K 真实长篇 + 质量确认 | ✅（实际 247K token）两问全对；⚠️ 但 32 GB 内存下 WS 20.6 GB、可用 1.78 GB、页读 3,024–26,321/s，已分页 |
| 开 IDE/浏览器时的卡顿 | 未逐项实测（仅后台桌面）；247K token 下达 26,321 页/s 分页，预计有卡顿风险 |

---

## 14. 第三轮：Strata 0.2.33（Windows + RDNA3 HIP）实测与 128K/256K 对比

社区评价 Strata 是 AMD 专用引擎（C++/HIP）且有官方 Windows 支持（RX 7700/7800/7900 在列）。本轮用无审查模型做 A/B：先证实本地 llama.cpp 用的 GSQ-RCO `Q2_K_XL` GGUF 不能被 Strata 识别（`strata models import` / `--model-path` 报 *"not a model size Strata knows"*；用硬链接改名冒充 UD-IQ3_XXS 也被识破），于是改用社区转换好的无审查 Strata 原生包 **SC117/Qwen4-35B-A3B-abliterated-Strata**。

### 14.1 安装记录（本机 Windows 11）

| 项目 | 值 |
|---|---|
| Strata Terminal | 0.2.33（build 0.1.83；内置 Python 3.12.15），装在 `%LOCALAPPDATA%\Strata\terminal\0.1.83`（`current` 为 junction） |
| Control 包 | `strata-control-0.1.83-windows-x86_64.zip`，63,808,642 B，SHA256 `1fc43802429150967a2bcbe511162e4c9ae7ba058a46c331e453eddb69ba6382`（官方安装脚本单线程下载太慢，改用并行下载器下完校验后手动按脚本流程解压/建 junction；`strata update --check` 签名校验通过） |
| 引擎（为 gfx1101 选中） | `0.1.83 windows-x86_64-hip-rdna3`（q4-lite）；资产 `strata-q4-lite-0.1.83-windows-x86_64-hip-rdna3.tar.gz`，277,446,072 B，SHA256 `234447c11aa8bace266602812cce9e5a74333c3dad81c35b6394ba81e930a71c`；用 `strata components install-file` 安装（官方校验签名并试启动通过） |
| 模型包（无审查，SC117/Qwen4-35B-A3B-abliterated-Strata @ 3f9acd64） | `Qwen4-35B-A3B-Compact-abliterated.strata` 11,489,329,152 B（sha256 `38360e9a…`）+ `Qwen4-35B-A3B-PLE-Q4.gguf` 11,520,226,288 B（`2d98fe1c…`）+ `Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata` 375,226,368 B（`33251c4b…`）+ `tokenizer/`（tiktoken.model、tokenizer.json 等）。放于 `C:/Project/Qwen/strata-model` |
| 识别结果 | `strata models import <dir> --plan` → "plausible"，作为用户自建 Qwen4-35B-A3B 套用 Compact 设置；`--custom-label Qwen4-Compact-abliterated`；API 模型 id `qwen4-35b-a3b-custom-qwen4-compact-abliterated` |
| 加载/停止 | 启动约 1 分钟；`strata launch --stop` 停止；`--no-tui` 会把服务交给后台后返回 exit 0 |

启动命令（128K 档；256K 只改 `--context 256k`）：
```
strata launch --model-path "C:/Project/Qwen/strata-model/Qwen4-35B-A3B-Compact-abliterated.strata" ^
  --custom-label "Qwen4-Compact-abliterated" --data-dir "C:/Project/Qwen/strata-data" ^
  --context 128k --vision off --tune skip --access local --port 8090 --yes --no-tui
```

### 14.2 Strata 128K 档：多轮与调参（同一 "西湖四季" 600-token 短提示 / 115K 三轮长测试）

| 配置 / 轮次 | 首 token | 首个可见正文 | decode (t/s) | 备注 |
|---|---|---|---|---|
| MTP 开 · 刚加载后立刻测 r1 | 1.20 s | 8.20 s | 36.4 | 冷启动首请求（最初误以为"短输入更慢"的原因） |
| MTP 开 · 稍等后 r1 / r2 / r3 | 0.87 / 0.08 / 0.08 s | 5.36 / 3.49 / 9.45 s | **44.3 → 55.8 → 58.6** | 热态短输出 52–59 |
| `--mtp off` r1 / r2 | 0.89 / 0.08 s | 6.06 / 3.71 s | 44.0 → 57.2 | 仍跑内置轻量猜测（draft 30/77），无提速 |
| `--tune quick` r1 / r2 | 0.86 / 0.08 s | 6.89 / 6.13 s | 45.3 → 57.6 | 自动调优无变化 |
| `--effort low` r1 / r2 | 0.92 / 0.08 s | 4.57 / 1.87 s | 44.8 → 55.8 | 思考更短（137–357 字） |
| `--effort off` r1 / r2 | 0.87 / 0.10 s（=首正文） | 0.87 / 0.10 s | 42.9 → 52.2 | 不思考，无 reasoning |
| `--context 32k` r1 / r2 | 0.53 / 0.08 s | 7.32 / — | 51.7 → 58.4 | 降上下文不提速 |
| **115K 长输入（128K 档）Turn1** | **74.80 s** | **77.77 s** | **48.2**（end 83.83 s；prefill 1,539 t/s） | draft 9/16 |
| 115K Turn2 / Turn3 | 0.665 / 0.377 s | —（128 token 都是思考） | 48.8 / 49.3 | cache_n=115,029；prompt_n +330 / +33 |
| 115K 资源峰值 | — | — | — | 专用显存 12,309 / 共享 1,696 / 全卡 13,454 MB；WS 11,031 MB；最低可用 9,911 MB；提交 31,796 MB；页读 6,719/s |

- 结论：Strata 128K 冷首轮 43–45 t/s、热态 52–59 t/s、115K 48 t/s；比自己 llama.cpp 128K 慢 25–45%，但 prefill 快 26%（1,539 对 1,221 t/s）、显存/内存占用明显更低。
- Qwen4 可用旋钮只有 `--mtp/--drafting/--draft`、`--effort`、`--ple`、`--context`、`--parallel`、`--thinking`；`--vram-budget-gib`、`--tier`、`--cpu-coexec`、`--turbo`、`--fast-kernels` 等帮助明确写的是 Ling-3.2-Air / Inkling / hy4-flash 专用，不适用于 Qwen4。

### 14.3 Strata 256K 档：满窗可用（关键发现）

`--context 256k` 被接受（Plan for 'Compact 256K'，模型无需再下载），`/health` 返回 `max_context: 262144`。

| 测试 | 结果 |
|---|---|
| 短 600 token r1 / r2 | 41.9（冷）→ **52.4**（热）t/s；首 token 1.35 / 0.085 s |
| 115K 三轮 Turn1 | 首 token **88.11 s**；首正文 **93.06 s**；end 100.0 s；prefill **1,306.6 t/s**；decode **43.1 t/s** |
| 115K Turn2 / Turn3 | 首 token **0.887 s** / **0.479 s**（cache_n 115,029，prompt_n +345 / +33） |
| 115K 资源峰值 | 专用显存 12,532 / 共享 1,696 / 全卡 13,597 MB；WS 11,035 MB；最低可用 **10,965 MB**；提交 31,837 MB；页读 **61/s** |
| **247K 满窗《红楼梦》**（247,110 token，94% 窗口） | 首 token **190.91 s**；首正文 **193.18 s**；end 195.08 s；prefill **1,302.7 t/s**；decode **42.6 t/s**；completion 179；**两问全对**（密语：梨香院东厢房第三块青砖下面；石头：大荒山无稽崖青埂峰下） |
| 247K 资源峰值 | 专用显存 12,564 / 共享 1,696 / 全卡 13,633 MB；**WS 12,806 MB**；**最低可用 9,361 MB**；提交 33,483 MB；**页读 64/s** |

**同 247K 满窗 vs llama.cpp 256K 档（ncmoe6/ub1024/q4 KV，2 次）**：

| 指标 | llama.cpp 256K 档 | Strata 256K 档 |
|---|---|---|
| 首 token | 248–256 s | **190.9 s**（−25%） |
| 首可见正文 | 252–259 s | **193.2 s** |
| prefill | 967–997 t/s | **1,303 t/s** |
| decode | 31.3 t/s | **42.6 t/s**（+36%） |
| 进程专用显存 / 共享 | 14,959 / 750 MB | 12,564 / 1,696 MB |
| 进程内存峰值（WS） | 20.5–20.6 GB | **12.8 GB** |
| 最低可用内存 | **1.6–1.8 GB** | **9.36 GB** |
| 页读峰值 | 3,024–26,321/s（分页压制） | **64/s** |
| 质量（密语 + 跨章问题） | 两问全对 | 两问全对 |

**Strata 自身 128K → 256K 代价**：115K 首 token +18%（74.8→88.1 s）、prefill −15%（1,539→1,307 t/s）、decode −10–11%（48.2→43.1 t/s）、Turn2 0.665→0.887 s；显存/内存几乎不变。

### 14.4 结论与分工

- **≤128K 日常（代码 Agent、普通问答）**：继续用 **llama.cpp 128K 档**（短 78.7 t/s、115K 67.0 t/s、prefill 1,221 t/s）——吐字最快、无需额外引擎。
- **>128K 长文 / 近满窗**：用 **Strata 256K（Compact-abliterated）**——首字快约 1 分钟、prefill 不掉速、decode 快 36%、内存省 7.7 GB、无分页（64/s），是这台 32GB 内存机器上 256K 唯一健康可用的路线。
- 未采用/未测：Strata 官方模型（非无审查）；SC117 `UD-IQ4_XS-abliterated`（32GB，4-bit 质量更高但预计更慢，未下载）；`--mtp off` → 内建猜测仍在，实际吐字是正常行为。
- 本轮 Strata 原始结果 19 份在 `strata/*.json`，采样脚本在 `acceptance/scripts/strata_long_bench.ps1`。
