# `soda_carb` 数据契约与接口规范

## 1. 核心数据契约

### 1.1 `CarbRuleVersion` (`column_ledger.contracts`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `version_id` | `str` | 碳化工艺版本唯一标识（如 `carb-v1`） |
| `revision` | `int` | 乐观锁单调递增修订号 |
| `co2_ref` | `float` | 窑气 CO2 体积分数中心参考值 |
| `temp_ref` | `float` | 碳化塔底温度中心参考值（摄氏度） |
| `titer_ref` | `float` | 氨盐水滴度中心参考值 |
| `feature_scales` | `tuple[float, float, float]` | 三个特征对应的缩放尺度 |
| `zero_var_floor` | `float` | 零方差保护下限，低于该值时缩放输出置 `0.0` |
| `learning_rate` | `float` | 结晶率模型微批更新步长 |
| `grad_clip_norm` | `float` | 梯度 L2 范数裁剪阈值 |
| `crust_z_limit` | `float` | 结疤离群残差阈值 |
| `high_load_flow_min` | `float` | 高负荷保护判定的氨盐水流量下限（m3/h） |

### 1.2 `TowerSample` (`ammonia_feed.contracts`)

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `sample_uid` | `str` | 采样点全局唯一主键，用作归约排序键 |
| `tower_no` | `str` | 碳化塔编号（如 `T01`；检修占位可标记 `PAD`） |
| `sampled_ts` | `int` | 采样 Unix 秒级时间戳 |
| `kiln_co2_pct` | `float` | 窑气 CO2 百分比 |
| `bottom_temp_c` | `float` | 塔底温度（摄氏度） |
| `titer_nd` | `float` | 氨盐水滴度 |
| `brine_flow_m3h` | `float` | 进塔氨盐水流量（m3/h） |
| `observed_yield` | `float` | 实测重碱结晶率（0.0 ~ 1.0） |
| `is_idle_pad` | `bool` | 检修空塔或批对齐填充标记 |
| `shard_tag` | `str` | 所属分片标识 |

### 1.3 `TowerReducedStats` (`tower_reduce.contracts`)

记录经锚点平移高精度十进制二叉树归约后的全局或分片充分统计量，包含：
- `version_id`: 绑定的规则版本
- `active_count`: 有效非填充样本数
- `total_weight`: 有效掩码总权重（十进制字符串精确存储）
- `feature_means` / `feature_vars`: 归一化特征均值与总体方差三元组
- `yield_mean` / `yield_var`: 重碱结晶率均值与总体方差
- `grad_vector` / `bias_grad`: 面向当前权重的精确平均梯度
- `anchor_tuple` / `shifted_s1` / `shifted_s2`: 用于无损分片合并的锚点平移内部累加项

## 2. SQLite WAL 表结构 (`column_ledger`)

- `carb_rule_versions`: 存储规则版本 JSON、激活标记与 `revision` 乐观锁字段。
- `carb_checkpoints`: 存储按 `checkpoint_id` 与 `batch_id` 索引的模型权重、偏置、累积样本数及父检查点指针。
- `carb_idempotency`: 存储 `batch_id`、`payload_digest` 与返回摘要 JSON，保障重放幂等。
- `carb_quarantine`: 存储被隔离的塔分片、隔离原因码、残差指标与时间戳。
- `carb_audit_log`: 记录版本切换、批次提交、分片撤回与回滚的不可变审计流水。
- `carb_adopted_readings`: 每个已提交批次按 `(batch_id, sample_uid)` 唯一存储**实际采纳**的读数（含门禁原因与来源 `INGEST`/`RETEST`）。同批重复采样编号在此之前已折叠为一行；对账只能基于本表重建，不能基于原始上报体。
- `carb_retest_decisions`: 不可变的迟到复测裁决流水，记录 `ADOPTED`/`REJECTED`、裁决依据码（死区、物理包络、门禁失败、跨工艺版本、原读数不存在等）、最大相对偏差与前后结晶率。

### 2.1 并发与一致性保证

- 所有写事务以 `BEGIN IMMEDIATE` 开启并配合 `busy_timeout=5000`，跨进程写入者在 WAL 写锁上排队。
- 检查点提交携带 `expected_parent_checkpoint_id` 乐观校验：若父检查点已被其他进程推进，账本抛出 `LedgerConcurrencyConflict`，pipeline 重新读取最新检查点、重算梯度与计数后重试，保证每个有效并发批次都独立入账，`samples_seen` 不丢失。
- 进程内由 pipeline 级 `RLock` 串行化；同 `batch_id` 并发提交只有一个真正建检查点，其余走幂等回执。
- 显式指定非激活工艺版本的上报抛出 `StaleVersionRejectedError`，HTTP 映射为 `409 STALE_VERSION_REJECTED`。

## 3. HTTP 接口契约

所有接口均返回 `application/json; charset=utf-8` 响应体，错误响应统一包含 `error` 与 `code` 字段。

- `GET /healthz` -> `200 {"status": "ok", "active_version": "...", "checkpoint_seq": N}`
- `GET /routes` -> `200 {"routes": [...]}`
- `GET /v1/versions/current` -> `200 {CarbRuleVersion 字段}`
- `GET /v1/quarantine` -> `200 {"items": [...]}`
- `POST /v1/towers/ingest` -> 请求体包含 `batch_id`, `window_start_ts`, `window_end_ts`, `samples`；返回聚合统计、更新后权重及检查点 ID。`feed_counts` 额外包含 `submitted`、`unique` 与 `duplicate_uid_dropped`；同批重复 `sample_uid` 按确定性全字段次序只采纳一条，微批在去重集合上切分，因此微批结果与整批严格一致。
- `POST /v1/towers/reconcile` -> 两种模式：
  - 传 `batch_ids`（推荐）：从 `carb_adopted_readings` 重建各批**采纳读数**后对账，返回 `source="ADOPTED_LEDGER"`、每批采纳计数与五态等价对拍误差，重复编号与已采纳复测均不会扰动样本数。
  - 传 `window_start_ts`/`window_end_ts`/`samples`：保留对临时上报体的直接对账（不落账）。
- `POST /v1/towers/retest` -> 迟到复测裁决。请求体为完整采样字段加 `batch_id`；系统依据“原读数是否存在、工艺版本是否一致、是否通过同一上报表门禁、物理量包络、2% 死区、50% 离群上限”裁决 `ADOPTED`/`REJECTED` 并回传 `basis_code`/`basis_detail`。采纳只**前向替换** `carb_adopted_readings` 中的生效读数，已发检查点与回执保持不可变。
- `POST /v1/towers/retract` -> 请求体包含 `shard_tag` 与 `reason`；返回撤回结果及回滚恢复后的检查点快照，同时清理被撤批次的采纳读数。
