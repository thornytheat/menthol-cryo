# menthol_cryo 数据契约与接口规范

## 1. 核心业务实体与数据字典

### 1.1 冷浴测点读数（`BathProbeReading`）

| 字段名 | 类型 | 物理含义与约束 |
| --- | --- | --- |
| `tank_code` | `str` | 冷冻析晶槽编号，如 `CRYO-T01` |
| `chill_stage` | `str` | 降温阶段标识，如 `PRECOOL`、`NUCLEATION`、`GROWTH` |
| `probe_seq` | `int` | 冷管测点序号（非负整数） |
| `sample_ts_ms` | `int` | 采样毫秒时间戳，按半开窗 `[start_ts_ms, end_ts_ms)` 过滤 |
| `brine_temp_c` | `float` | 冷媒盐水温度（℃），有效区间 `[-45.0, 20.0]` |
| `optical_rot_deg` | `float` | 旋光度（°），有效区间 `[-60.0, -5.0]`（左旋为负值） |
| `seed_dose_g` | `float` | 晶种投加量（g），有效区间 `[0.0, 500.0]` |
| `supercool_k` | `float` | 过冷度（K），有效区间 `[0.0, 35.0]` |
| `l_menthol_kg` | `float` | 实测左旋薄荷脑晶析量（kg），有效区间 `[0.0, 2000.0]` |
| `valid_mask` | `bool` | 冷管有效标志；空冷管填充槽位为 `False`，必须零贡献 |

### 1.2 探头结霜哨兵与掩码语义

- 当 `valid_mask=False` 时，该槽位视为空冷管填充占位符，既不参与均值/方差/缩放因子统计，也不贡献任何样本权重、损失或梯度分量。
- 当任一数值字段为 `NaN`、`Inf`、结霜哨兵值（默认 `<= -900.0` 或 `>= 9000.0`）或超出当前 `ProcessRuleVersion` 配置的物理边界时，`chiral_scaler` 将其标记为 `frost_sentinel` 并置零贡献，同时在 `SentinelAudit` 中计入过滤统计。

### 1.3 析晶梯度模型与四维特征缩放

对每个有效样本构造四维缩放特征向量 `x = [z_brine, z_optical, z_seed, z_supercool]`：

- `z_brine`：冷媒温度经平移双遍均值/标准差缩放并截断至 `[-8.0, 8.0]`。
- `z_optical`：旋光度经平移双遍均值/标准差缩放并截断至 `[-8.0, 8.0]`。
- `z_seed`：晶种投加量经安全对数域缩放 `log1p(max(0.0, seed_dose_g))` 后再做平移标准化。
- `z_supercool`：过冷度经工艺基准偏移比值 `log1p(max(0.0, supercool_k) / max(1e-6, ref_supercool_k))` 后标准化。

给定当前模型参数向量 `w = (w0, w1, w2, w3)`，样本预测左旋晶析量 `y_hat = dot(w, x)`，残差 `r = y_hat - l_menthol_kg`，加权平方误差梯度贡献为：

- `grad_j = 2 * sample_weight * r * x_j`
- 归约阶段按规范键 `(tank_code, chill_stage, probe_seq, sample_ts_ms)` 排序并将 `grad_j`、损失与有效权重按固定 `1e-12` 量化后在 `Decimal` 域累加，最终除以总有效权重得到批均值梯度。

### 1.4 工艺规则版本与 SQLite WAL 表结构

`tank_journal` 在 SQLite WAL 模式下维护五张持久化表：

1. `process_rule_versions`：`version_id`（主键）、`status`（`active` / `rolled_back` / `retired`）、物理边界 JSON、漂移阈值、`created_at_ms`。
2. `batch_commits`：`(tank_code, batch_card)` 唯一索引、`rule_version`、`sample_count`、`digest_sha256`、`verdict_status`、`committed_at_ms`。
3. `tank_checkpoints`：`tank_code`（主键）、`rule_version`、`revision`（乐观锁整数）、`weights_json`、`step_index`、`cumulative_yield_kg`、`updated_at_ms`。
4. `quarantine_tickets`：`ticket_id`（主键）、`tank_code`、`batch_card`、`shard_id`、`rule_version`、`drift_score`、`weight_factor`、`reason`、`created_at_ms`。
5. `retraction_ledger`：`retraction_id`（主键）、`tank_code`、`batch_card`、`probe_key`、`delta_yield_kg`、`applied_at_ms`。

## 2. 漂移门限、异构混晶隔离与迟到复检撤回

- **批间漂移门限**：比较批次平均左旋晶析量与历史基线的相对偏离及绝对偏离；超过 `max_yield_drift_ratio` 时由 `purity_arbiter` 标记隔离状态，阻断异常梯度直接写入主检查点。
- **异构混晶分片降权隔离**：当某分片内部旋光度与左旋晶析量比值显著偏离正常分片中位数（由稳健绝对偏差判定）时，将该分片标记为混晶异常，施加降权因子 `quarantine_weight_factor`（如 `0.1` 或 `0.0`）并写入 `quarantine_tickets`。
- **迟到旋光复检撤回**：质检室延迟返回复检修正时，通过 `retract_late_assay` 精确扣除原样本贡献并重新校准累积晶析量与权重残差，写入 `retraction_ledger` 防重复冲销。

## 3. CLI 与 HTTP API 规范

### 3.1 CLI 子命令

- `python3 -m menthol_cryo.cli demo`：使用内置冷浴数据集执行全链路处理，输出包含 `active_version`、`reconcile_digest`、`batch_drift`、`quarantine_count` 与 `checkpoint_revision` 的 JSON。
- `python3 -m menthol_cryo.cli bench --items 1000 --batch-size 32`：输出处理吞吐 `items_per_sec`、单批 `p95_latency_ms`、峰值内存 `peak_memory_kb` 以及线性扩展比 `scaling_ratio`。
- `python3 -m menthol_cryo.cli fault-replay`：执行五态重排等价（逐条/微批/合批/乱序/空管填充多分片）与规则版本回滚脏批隔离对拍，输出严格等价校验 JSON。
- `python3 -m menthol_cryo.cli serve --host 0.0.0.0 --port 18605`：启动 HTTP API 服务。

### 3.2 HTTP 端点

- `GET /healthz` → `200 OK`，返回 `{"status": "ok", "active_version": "...", "db_mode": "..."}`。
- `GET /routes` → `200 OK`，返回已注册端点列表。
- `POST /api/tanks/batches` → 提交冷浴批次 JSON（含 `tank_code`、`batch_card`、`rule_version`、`window`、`readings`），返回 `200 OK` 或冲突/版本错误码（`409`/`400`）。
- `GET /api/tanks/checkpoints?tank_code=...` → 返回析晶槽检查点详情或全部槽位列表。
- `POST /api/tanks/versions/rollback` → 提交 `{"target_version": "...", "reason": "..."}`，回滚规则版本并返回新激活版本与重置后的累积器摘要。
- `POST /api/tanks/reconcile` → 提交冷浴读数集并返回五态重排等价报告与批前后对账摘要。
