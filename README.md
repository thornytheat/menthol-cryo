> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# menthol_cryo — 薄荷素油冷冻析晶槽左旋晶析量微批梯度累积与重排等价引擎

`menthol_cryo` 面向薄荷素油低温冷冻析晶产线的批量建模与在线校准场景，围绕冷浴多测点采样构建了一套纯 Python 3.11 标准库实现的数值对齐与梯度累积系统。系统保证冷浴批次在逐条、微批、合批、乱序及空管填充多分片五种执行路径下的左旋薄荷脑晶析量梯度严格等价，并借助 SQLite WAL 日志持久化工艺规则版本、幂等批次凭证、乐观锁检查点与异构混晶隔离记录。

## 本地快速验证与 CLI 运行

本项目零第三方依赖，仅依赖 Python 3.11 标准库，可直接在本地运行全量单元测试与命令行诊断任务：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

执行完整冷浴析晶管线演示、规模化性能基准与五态重排等价回放：

```bash
PYTHONPATH=src python3 -m menthol_cryo.cli demo
PYTHONPATH=src python3 -m menthol_cryo.cli bench --items 1000 --batch-size 32
PYTHONPATH=src python3 -m menthol_cryo.cli fault-replay
```

启动本地 HTTP 服务（默认监听 `18605` 端口）：

```bash
PYTHONPATH=src python3 -m menthol_cryo.cli serve --host 0.0.0.0 --port 18605
```

## 核心子包与数据流

系统按严格无环依赖划分为七个独立业务子包（均通过 `contracts` 与 `service` 门面通信）：

- `oil_chunker`：按半开降温时段 `[start_ts_ms, end_ts_ms)` 截取冷浴测点读数，执行规范测点键排序、微批切分与空冷管填充掩码生成。
- `chiral_scaler`：过滤探头结霜哨兵值与超界读数，采用平移双遍方差与零方差保护对旋光度、过冷度与冷媒温差做缩放，严格保证空冷管填充位零贡献。
- `crystal_fold`：对单槽及多槽分片梯度执行规范键排序与高精度定点归约，提供可结合分片合并算子，消除浮点累加顺序偏差。
- `coolant_accum`：执行带规则版本校验的微批梯度累积、全局 L2 范数裁剪与晶种投加衰减步长调度，并通过乐观锁持久化检查点。
- `purity_arbiter`：执行批间左旋晶析量漂移门限裁决、异构混晶异常分片降权隔离、迟到旋光复检精确撤回以及版本回滚后的脏批拦截。
- `tank_journal`：基于 SQLite WAL 模式的持久化账本，管理工艺规则版本状态、幂等批次卡号 `batch_card`、乐观锁修订号检查点与隔离撤回记录。
- `menthol_replay`：汇总批前后晶析量对账摘要、五态等价对拍以及 O(N) 吞吐与峰值内存验证。

## HTTP API 端点概览

服务内置标准库 `ThreadingHTTPServer`，提供以下 JSON 接口：

- `GET /healthz`：服务健康检查与当前激活工艺版本状态。
- `GET /routes`：返回全部已注册路由与方法清单。
- `POST /api/tanks/batches`：提交冷浴析晶批次（按 `batch_card` 幂等落账），返回梯度折叠、漂移裁决与检查点更新结果。
- `GET /api/tanks/checkpoints`：查询指定析晶槽或全部析晶槽的最新检查点及乐观锁版本号。
- `POST /api/tanks/versions/rollback`：回滚激活的析晶工艺规则版本并重置活跃累积器，拦截过期版本批次污染。
- `POST /api/tanks/reconcile`：触发给定读数集的五态重排等价与批前后对账校验。

## 文档索引

- 架构与模块边界设计：`docs/DESIGN.md`
- 数据契约、数值模型与接口规范：`docs/SPEC.md`

## 可选容器化部署

如需在独立容器环境中运行 HTTP 服务，可使用仓库根目录配置一键构建与停止：

```bash
docker compose up -d --build
docker compose down --remove-orphans
```
