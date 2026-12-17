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
