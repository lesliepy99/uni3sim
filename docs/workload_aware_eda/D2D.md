# 步骤 1：独立两芯粒 D2D integration

本版本在保留计算架构和原生 Scheduler 的条件下，增加独立的物理 integration 输入与 `analytical_d2d_v1` 通信后端。它用于验证确定性的带宽/延迟敏感性，不代表封装工艺、协议电路或硬件精度已经得到验证。

后续补充已开放两颗同构自定义 `chiplet_*` 分析模型与正常字节容量预算，见 [CHIPLETS.md](CHIPLETS.md)。下文的 A800 与 8 debug blocks 指最初的三组 D2D 回归场景；这组历史回归继续保留。

## 当前范围

- 一个封装、两颗同构计算 die，分别映射到 rank 0 和 1。
- 各 rank 使用已有 A800 计算模型及私有本地 HBM；总计算资源不做芯粒切分。
- vLLM 0.11 CPU 原生 Scheduler，dense、TP2/PP1/DP1/CP1。
- 同步 eager、reference 执行、device-only、roofline 算子定价。
- Ring AllReduce 和 AllGather；无误码、无重传。
- 聚合通信资源模型：一次 collective 占用两个端点及共享 fabric。

Prefix caching、异构池、MoE/EP、PP、任意拓扑和共享 HBM 不在本版 CLI 支持范围。当前样例固定两请求和 8 个调试 KV Block，适合机制验证，不用于推断真实容量或承载能力。

## 输入配置

示例：[基准配置](../../configs/integration/two_die_baseline.json)。

```json
{
  "schema_version": 1,
  "design_id": "two_die_reference",
  "chiplets": [
    {"die_id": "compute0", "rank": 0},
    {"die_id": "compute1", "rank": 1}
  ],
  "fabric": {
    "kind": "two_die_full_duplex",
    "bandwidth_bytes_per_s": 200000000000,
    "one_way_latency_ns": 20,
    "startup_latency_ns": 0
  },
  "provenance": {
    "source_kind": "analytical_scenario",
    "description": "Illustrative effective payload link parameters."
  }
}
```

字段含义：

| 字段 | 口径 |
| --- | --- |
| `bandwidth_bytes_per_s` | 每个方向的有效 payload 带宽，B/s，已包含声明的编码/封装开销折损 |
| `one_way_latency_ns` | 每个依赖通信轮次的一次单向固定链路延迟，ns |
| `startup_latency_ns` | 每个 collective 一次的固定启动开销，ns |
| `chiplets` | 物理 die 与软件 rank 映射，必须恰好覆盖 0 和 1 |
| `provenance` | 参数来源与说明；标签本身不构成精度验证 |

Schema 拒绝未知字段、重复 JSON key、重复 rank/die、非法单位字符串、布尔值、NaN/Infinity 及非正带宽。允许零链路/启动延迟。

当前直接接收有效带宽；不在配置内混用 lane 数、线速与效率。未来可在物理评估层派生带宽，再输出这一标准接口。

## 定价和资源归属

对两个 rank，令 S 为每 rank 输入 bytes，B 为每方向有效带宽，L 为单向链路延迟，A 为操作启动开销：

```text
AllReduce: T = S / B + 2L + A
AllGather: T = S / B +  L + A
```

单位统一转换后计算。AllReduce 对应两轮 Ring 数据交换、每 rank 共发送 S；AllGather 的 S 为输入分片，不是两 rank 聚合后的总量。

本模型计算网络服务，未新增本地归约计算、端点访存、分包、FEC 或信用往返机制。它不调用既有 NVLink custom-all-reduce 服务，也不加载 ProtoBridge 开发 profile。时间线负责 aggregate call 争用，预测器不再次扣除竞争负载。

后端通过现有 dispatch 边界接入；后续可单独扩展显式拓扑或协议后端。

## 配置、缓存与追溯

- `--integration-config` 指定物理输入，`--collective-backend analytical_d2d_v1` 显式选择该后端。
- 计算硬件 YAML 保持独立，不将 D2D 参数写入厂商硬件带宽字段。
- 规范化配置的 SHA256 绑定设计、映射、参数和来源；原文件 SHA256 单独保存。
- D2D 参数以不可变 dataclass 随 CollectiveConfig、工作负载及 PhysicalTransferConfig 传递。
- KernelPredictionMemo 的完整契约包含这些参数，已验证相同硬件甚至相同声明 digest 下的参数变化也不会误用缓存。
- 运行器追踪 integration 文件；执行结果保存自包含配置及后端 provenance，并检查文件未在执行期间变化。
- 集合通信的 artifact 包含参数及 digest，资源统计使用 integration 带宽。

## 运行三个对照场景

环境准备见 [原生基线说明](BASELINE.md)。从仓库根目录运行：

```bash
.venv/bin/python scripts/evaluation/serving/run_d2d_evaluation.py \
  --run-dir experiment_logs/serving/eda_d2d_tp2_sweep \
  --cpu-run
```

默认读取 [三场景 manifest](../../configs/evaluation/experiments/eda_d2d_tp2_sweep.json)：

| 场景 | 每方向 GB/s | 单向 ns | 启动 ns |
| --- | ---: | ---: | ---: |
| baseline | 200 | 20 | 0 |
| lower_bandwidth | 20 | 20 | 0 |
| higher_latency | 200 | 200 | 0 |

这些是分析场景，不是三种已验证工艺。通过 `--manifest` 使用其他 integration 文件和 case；比较器要求固定硬件、模型、请求及计算/通信工作量。

其他入口：

```bash
# 配置预检，不执行 simulation
.venv/bin/python scripts/evaluation/serving/run_d2d_evaluation.py \
  --run-dir experiment_logs/serving/eda_d2d_tp2_sweep --dry-run

# 对已经成功的场景重新汇总
.venv/bin/python scripts/evaluation/serving/run_d2d_evaluation.py \
  --run-dir experiment_logs/serving/eda_d2d_tp2_sweep --summarize-only

# 运行机制与回归检查
.venv/bin/python -m unittest discover -s evaluation/serving/integration -v
```

运行目录已含 case 时使用新的目录，或按现有运行器约束使用 `--resume`。恢复运行仍会检查配置、代码与环境身份。

## 自动验收与输出

评估入口复用现有 experiment runner。每个 case 保留日志、command_manifest、result.json、settings.md 和 HTML 报告，随后输出 `d2d_summary.json`、CSV 和 Markdown。

自动检查：

1. wrapper 成功、输入请求绑定与代码身份一致，原生 CPU TP2 请求全部完成。
2. config digest 和链路参数完整传递到每次 collective。
3. 所有调用依赖和通信资源预留正确。
4. 通信区间与公式服务时间一致，step makespan 与调度进度一致。
5. 各场景硬件、模型、请求、计算工作和通信 bytes 不变。
6. 根据参数变化计算的通信耗时差，与实际预测差一致。
7. 对当前固定同步负载，每步通信服务增量进入该步完成时间。

第 7 项利用该短负载中 collective 位于关键路径的性质，不能推广为任意重叠场景下的全局等式。固定请求下 batch 组成不变；本实验验证时间反馈，不声称已经观察到 batching 变化。

本地完整运行产物：

- [汇总](../../experiment_logs/serving/eda_d2d_tp2_sweep/d2d_summary.md)
- [机器可读验收](../../experiment_logs/serving/eda_d2d_tp2_sweep/d2d_summary.json)
- [基准报告](../../experiment_logs/serving/eda_d2d_tp2_sweep/baseline/result.html)
- [降低带宽报告](../../experiment_logs/serving/eda_d2d_tp2_sweep/lower_bandwidth/result.html)
- [增加延迟报告](../../experiment_logs/serving/eda_d2d_tp2_sweep/higher_latency/result.html)

`experiment_logs/` 被 Git 忽略，这些结果在新 clone 中需要重新运行生成。

## 精度边界和下一步

A800 + analytical_launch 的 `unsupported_a800_analytical_launch` 状态保留；D2D 资源单独标记为 `projected_analytical_d2d_scenario`。当前输出用于机制和敏感性验证，不能作为真实封装性能、论文硬件精度或 DSE 优劣的证据。

后续先完善独立消息尺寸扫描和参考验证，再进入步骤 2：四颗及以上芯粒、显式端口/链路、路由和局部争用。协议与物理参数派生可沿当前配置和 dispatch 边界逐步扩展。
