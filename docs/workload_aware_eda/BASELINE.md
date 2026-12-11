# 阶段 0：本地基线运行记录

本记录对应 2026-12-11 的 CPU 仿真。验证范围为执行链路、原生调度及通信时间依赖；不代表真实 GPU 执行或硬件性能精度验证。

## 配置与完成情况

| 项目 | TP=1 基础检查 | TP=2 原生基线 |
| --- | --- | --- |
| 模型 | Qwen3-4B BF16 | Qwen3-4B BF16 |
| 硬件模型 | A800 | A800，每 rank 使用一个硬件实例 |
| 后端 | conformance | 原生 vLLM 0.11.0 Scheduler，CPU 隔离进程 |
| 执行配置 | eager、roofline、analytical_launch | eager、roofline、analytical_launch |
| 请求 | 两个请求，同时到达，各 4 个输入和 4 个输出 token | 相同 |
| 运行器状态 | success | success |
| 完成请求 | 2/2 | 2/2 |
| 调度 step | 4 | 4 |

TP=2 使用 [独立 manifest](../../configs/evaluation/experiments/eda_baseline_vllm_tp2.json)。两个 rank 目前代表两个硬件实例，尚未引入单封装总资源预算或自定义 D2D，不能直接解释为芯粒切分结果。

## 环境与复现

基础 conda 环境 `uni3sim` 未安装 vLLM/PyTorch。本次使用项目 `.venv`，继承该环境的基础依赖，并在隔离环境中安装 CPU Scheduler 依赖：

- Python 3.12；
- PyTorch 2.8.0+cpu，CUDA build 为 None；
- vLLM 0.11.0 官方 PyPI x86_64 wheel；
- Transformers 4.55.2、Pydantic 2.11.7；
- 完整可见包版本见 [环境快照](requirements-vllm011-baseline.txt)。

新环境可按该快照重建：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-deps \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -r docs/workload_aware_eda/requirements-vllm011-baseline.txt
```

`--no-deps` 用于恢复已列出的 CPU 控制面环境。它不安装 vLLM GPU/音视频/分布式执行的全部依赖，不适合作为实际模型推理环境。Scheduler 导入和运行已在该环境验证。仍需按主 README 准备 `build/lru_sim.so` 及固定 ProtoBridge 子模块。

从仓库根目录执行，新的 run-dir 必须尚未包含该 cell：

```bash
.venv/bin/python scripts/experiments/run_serving_experiments.py \
  --manifest configs/evaluation/experiments/eda_baseline_vllm_tp2.json \
  --run-dir experiment_logs/serving/eda_baseline_vllm_tp2 \
  --cpu-run
```

重新运行可选择新的 run-dir。使用已有目录时，遵守运行器的输入/环境校验和 `--resume` / `--rerun-success` 约束。依赖内容身份记录会使首次运行比仿真本身耗时更长。

## vLLM 源码身份兼容

官方 PyPI wheel 与仓库历史固定的完整 Python 包指纹不同，但所有 27 个关键源码文件均符合原有固定哈希。本次新增一个精确的官方包指纹兼容项，保留历史指纹、945 文件数量检查和全部逐文件检查。

- 官方 wheel：`vllm-0.11.0-cp38-abi3-manylinux1_x86_64.whl`。
- Wheel SHA256：`3861c75ff2b12e24f6d179ff5c084d791b42ded8675d76c8706697c79f68cd62`。
- Python 包 manifest：`bbdb44417f74916986eb0ab4e24998bb6a222c6c2ef57db8a662d77bb14d7aea`。
- 945 个已安装 Python 文件逐个与该官方 wheel 比对一致。
- 运行结果记录实际 manifest，不将其重标为历史包。

兼容检查覆盖：官方包接受、历史包接受、未知指纹拒绝、错误文件数拒绝、关键源码哈希不匹配拒绝，共 5 项通过。历史包接受项使用 manifest 替身检查兼容逻辑；本机实际执行的是官方 PyPI 包。

本地审计摘要：[vllm011_source_audit.json](../../build/vllm011_source_audit.json)。

## TP=2 验收结果

- 原生运行记录确认 version=0.11.0、platform=cpu、effective TP=2。
- CPU 设备隔离检查通过，没有执行 GPU 模型或加载权重；输出 token 来自长度控制的合成反馈。
- 共 4,416 次 kernel call，包含 292 次 AllReduce、4 次 AllGather。
- 核对了 6,740 条执行依赖，满足前驱完成后才开始后继。
- 每次集合通信保留 rank 0、rank 1 端点及共享 fabric 资源。
- 通信服务区间与预测耗时一致。
- 每个 step 的调度时长等于执行时间线 makespan，后续 step 从前一步完成时刻开始。
- schedule trace、scheduler progress 与执行时间一致。
- 运行器返回 0，输入请求绑定及 wrapper/child 代码身份一致。

通信输入字节统计采用 `per_rank_input` 口径：

| 操作 | 每 rank 输入 bytes | 次数 |
| --- | ---: | ---: |
| AllReduce | 40,960 | 73 |
| AllReduce | 10,240 | 219 |
| AllGather | 303,872 | 4 |

例如首个 embedding AllReduce 的输入为 8 行 × 2,560 元素 × 2 bytes = 40,960 bytes/rank。在当前 TP2 ring 和 200 GB/s 配置下，预测服务为 204.8 ns；已核对其依赖及资源预留。这是模型口径检查，不是链路实测。

## 产物

运行产物位于被 Git 忽略的 `experiment_logs/`，本地可查看：

- [交互报告](../../experiment_logs/serving/eda_baseline_vllm_tp2/vllm_tp2/result.html)
- [运行记录](../../experiment_logs/serving/eda_baseline_vllm_tp2/vllm_tp2/command_manifest.json)
- [完整结果](../../experiment_logs/serving/eda_baseline_vllm_tp2/vllm_tp2/result.json)
- [机制验收摘要](../../experiment_logs/serving/eda_baseline_vllm_tp2/vllm_tp2/verification.json)
- [TP=1 conformance 报告](../../experiment_logs/serving/eda_baseline_conformance/conformance/result.html)

这些本地结果链接和 `build/` 审计文件在新 clone 中需要重新生成；配置、版本快照及本说明用于复现。

## 适用边界与后续工作

当前结果保持 `unsupported_a800_analytical_launch`。该状态由现有时序分类逻辑对 A800 + analytical_launch 的组合明确给出，不能通过更换 Scheduler 或移除警告解决。

本次验证了原生调度和通信时间依赖，尚未完成：

- 通信带宽/延迟扰动后完整 serving 的对照实验；
- 独立通信级消息尺寸扫描与 P2P 验证；
- 启动、主机时序及硬件性能的独立精度验证；
- 自定义 2.5D D2D、任意拓扑和物理布局支持。

下一项工程任务是步骤 1：独立 integration 配置与 D2D 参数装配，并以本基线验证参数变化确实传递到通信、step 完成和服务指标。
