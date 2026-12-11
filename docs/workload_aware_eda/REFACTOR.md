# 可维护性重构：第一步——数据契约与代码分层

本轮严格限制为结构迁移：保留 `dense_bf16_roofline_v1` 数学公式、资源映射、内存假设、硬件 YAML、D2D 模型和原生 vLLM 调度行为。模型数值修订、身份/能力解耦、integration schema 与四芯粒网络分别属于后续步骤。

## 分层与职责

```text
现有虚拟模型 WorkloadNode
    ↓ serving/kernel_lowering/analytical_lowering.py
KernelSpec：原始 shape / variant / dtype / 语义 attributes
            + 显式 analytical_model
    ↓ kernel/analytical/models.py：明确的静态模型声明
    ↓ kernel/analytical/dense_bf16_v1.py
LogicalWork：数学操作计数 + 具名、带 dtype 的操作数读写 payload
    ↓ kernel/analytical/mapping.py
ResourceDemand：计算资源角色 + 存储层级读写量
    ↓ kernel/analytical/roofline.py
KernelPrediction / 需求报表
    ↓ 原有执行时间线与原生 Scheduler
```

- `src/kernel/chiplet.py` 只保留当前 YAML 消费端使用的模型常量和身份函数兼容导出；不再包含 lowering、算子公式、预测或报表函数。
- kernel 分析模块不导入 serving。`WorkloadKind` 到 `KernelKind` 的转换只在 serving 层发生。
- `KernelSpec.shape` 保留 M/N/K、heads、query/KV 长度等原始几何，不再装工作量。`variant` 保留 gemm/rmsnorm/prefill/decode 等语义，不再统一改名为 chiplet 专用 variant。
- 新增可选 `KernelSpec.analytical_model`。校验、预测、报表及序列化通过同一静态模型入口解析；原有 native 路径的默认值为 `None`。
- 所有计算模型先执行公共的 dtype/variant/launch/transfer 校验，再执行模型专属校验。分析模型分支不再提前退出 `KernelSpec.__post_init__`。
- 数学工作量与资源需求使用独立的不可变 dataclass，运算量不能与几何 shape 混用。具名操作数包含 dtype 和读写字节，不能把它们理解为物理 transaction。
- 原生内存 ABI 的绑定依据执行模型区分：分析模型保留 source receipt，但不因保留的语义 variant 而选择 native GPU cache/tile 程序。

## v1 数值保持与后续工作

`dense_bf16_v1.py` 冻结既有公式；`mapping.py` 显式命名 `dense_bf16_aggregate_resources_v1` 与 `compulsory_dram_v1`。第一步不统一已有 GPU 数学工作量函数，也不改变其标量或 softmax 计数。这些差异需要在第二步单独审核、版本化并重建基线。

当前仍保留 chiplet 身份、六个资源角色、BF16 dense TP2 软件边界和相应证据等级限制。这些不是本轮新增的能力声明，也没有放开未经验证的四芯粒、缓存、异构或异步路径。

第二步应集中处理模型/软件能力选择，逐步消除依据 `chiplet_*` 名称推断行为的分支，并抽取共享数学工作量；第三步再整理物理 integration、通信计划和通用 DSE 验收接口。

## 输出契约

新分析计算调用的 execution artifact 增加：

```text
analytical_model
analytical_work.schema_version = 1
analytical_work.logical_work
analytical_work.resource_demand
analytical_work.limitations
```

工作量证据与原始 shape 并列；不能再从 `shape.compute_tensor` 等字段取值。模型标识、原始语义、形状和属性进入完整 memo key。native 调用的既有序列化字段保持不变。

评估器可以读取历史 `chiplet_dense_v1` 结果用于回溯，但生产 lowering 不再生成这种表示。跨表示的 artifact hash 会改变，数值等价由逐调用回归单独验收。

## 严格验证

1. 重构前冻结 48 种实际算子形状和工作量：`evaluation/serving/integration/fixtures/dense_bf16_v1.json`。这是旧实现的独立记录，不是新代码重算的期望值。
2. 手算小矩阵、不同因果 query/KV 长度、瓶颈切换、操作数 dtype、不可变性、公共校验、未知模型、memo 隔离和分层依赖检查。
3. 六组原生 vLLM TP2 扫描完整重跑，继续校验公式、依赖、通信资源、Scheduler 反馈和原生 KV 分配。
4. 对照旧六组结果，要求每次调用的预测、全部执行区间和资源保留、source DAG、调用依赖、请求指标和容量预算精确一致；原始 shape/variant 与原始 WorkloadNode 精确一致。
5. 重新运行 A800 原生 TP2 和既有 D2D 机制回归，检查原有路径的工作量、通信量和耗时保持一致。

```bash
.venv/bin/python -m unittest discover -s evaluation/serving/integration -v

.venv/bin/python scripts/evaluation/serving/run_chiplet_evaluation.py \
  --cpu-run --run-dir experiment_logs/serving/eda_chiplet_tp2_refactor

.venv/bin/python -m evaluation.serving.integration.refactor_regression \
  --baseline-dir experiment_logs/serving/eda_chiplet_tp2_sweep \
  --run-dir experiment_logs/serving/eda_chiplet_tp2_refactor
```

完整扫描输出 `chiplet_summary.json/csv/md`；跨版本逐调用检查输出 `refactor_regression.json`。源码完整性身份在正式运行中保持不变；smoke 用于定位问题，不替代正式验收。
