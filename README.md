> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 纯碱氨碱法碳化塔母液重碱结晶率微批分片聚合与数值对齐 (`soda_carb`)

面向纯碱氨碱法碳化塔群（多座制碱塔并行通入氨盐水与石灰窑气）的重碱结晶率特征对齐、微批分片归约与模型权重更新系统。系统完全基于 Python 3.11 标准库实现，零第三方依赖，保障单条、微批、整批、乱序重排与检修空塔填充五种执行形态下的确定性数值一致，并通过 SQLite WAL 持久化碳化工艺版本、检查点、幂等回执与结疤隔离记录。

## 快速开始（本机 Python 3.11 直跑）

无需虚拟环境或外部依赖安装，直接在项目根目录执行全量单元测试与 CLI 诊断命令：

```bash
# 1. 运行标准库 unittest 全量测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. 若本机已安装 pytest，也可直接运行
PYTHONPATH=src pytest -q

# 3. 运行碳化塔微批聚合演示（输出 JSON 汇总）
PYTHONPATH=src python3 -m soda_carb.cli demo

# 4. 运行五态等价与大偏移/回滚故障回放
PYTHONPATH=src python3 -m soda_carb.cli fault-replay

# 5. 运行 O(N) 吞吐、P95 延迟与内存峰值基准
PYTHONPATH=src python3 -m soda_carb.cli bench --items 1600 --batches 16

# 6. 启动本机 HTTP 诊断与聚合接口（默认监听 8000）
PYTHONPATH=src python3 -m soda_carb.cli serve --host 127.0.0.1 --port 8000
```

## 系统模块与依赖拓扑

系统按单向无环拓扑（DAG）划分为 7 个物理独立的业务子包，跨模块交互仅通过各子包的 `contracts.py` 与 `service.py` 公开接口完成：

```text
column_ledger (M6)
   ├──> ammonia_feed (M1) ──> bicarb_norm (M2) ──> tower_reduce (M3)
   │                                                      │
   └────────────────────────────────────> crystal_accum (M4) ──> crust_guard (M5) ──> yield_probe (M7)
```

| 子包 | 职责摘要 |
| --- | --- |
| `soda_carb.column_ledger` | SQLite WAL 碳化规则版本表、检查点快照、幂等回执、结疤隔离与迟到分片撤回回滚 |
| `soda_carb.ammonia_feed` | 多座碳化塔氨盐水采样微批接入、时间窗前后边界截断与检修空塔零权重掩码 |
| `soda_carb.bicarb_norm` | 窑气 CO2 浓度/塔底温/滴度按版本中心化缩放、大偏移高精度差值与零方差防除零 |
| `soda_carb.tower_reduce` | 多塔分片锚点平移 Decimal 二叉树充分统计量归约与显式掩码加权融合 |
| `soda_carb.crystal_accum` | 重碱结晶率线性模型微批梯度累积、缩放范数裁剪与工艺版本代次强校验 |
| `soda_carb.crust_guard` | 塔壁结疤离群分片降权与隔离裁决，同时保护高负荷高流量正常塔群不被误杀 |
| `soda_carb.yield_probe` | 批前批后结晶率对账、五态等价对拍验证、故障回放与线性复杂度内存基准 |

## HTTP 接口与命令行能力

启动服务后可通过以下端点执行在线查询与微批处理：

- `GET /healthz`：服务存活与当前激活工艺版本检查。
- `GET /routes`：返回全部已注册 HTTP 路由清单。
- `GET /v1/versions/current`：查询当前生效的碳化特征缩放与模型超参版本。
- `GET /v1/quarantine`：查看因塔壁结疤或传感器异常被隔离的分片记录。
- `POST /v1/towers/ingest`：提交一批碳化塔采样记录并执行端到端聚合与检查点提交。多塔并发批次各自落检查点；同批重复采样编号只计一次（微批与整批结果严格一致）；显式指定非激活工艺版本返回 `409 STALE_VERSION_REJECTED`。
- `POST /v1/towers/reconcile`：传 `batch_ids` 时按各批**采纳读数**（而非原始上报体）做五态数值对齐与结晶率残差对账；也保留传完整采样体的临时对账模式。
- `POST /v1/towers/retest`：提交迟到复测读数，系统按门禁、物理包络、死区与离群规则裁决采纳或拒收并回传依据；采纳仅前向生效，已发回执与检查点保持不可变。
- `POST /v1/towers/retract`：撤回迟到或误报分片并回滚至上一已提交检查点状态。

详细数据契约与架构边界请参阅 `docs/SPEC.md` 与 `docs/DESIGN.md`。

## 可选容器部署

项目同时提供单容器部署配置，默认映射宿主机 `18516` 端口至容器 `8000` 端口：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18516/healthz
docker compose down --remove-orphans
```
