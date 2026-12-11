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

## 3. HTTP 接口契约

所有接口均返回 `application/json; charset=utf-8` 响应体，错误响应统一包含 `error` 与 `code` 字段。

- `GET /healthz` -> `200 {"status": "ok", "active_version": "...", "checkpoint_seq": N}`
- `GET /routes` -> `200 {"routes": [...]}`
- `GET /v1/versions/current` -> `200 {CarbRuleVersion 字段}`
- `GET /v1/quarantine` -> `200 {"items": [...]}`
- `POST /v1/towers/ingest` -> 请求体包含 `batch_id`, `window_start_ts`, `window_end_ts`, `samples`；返回聚合统计、更新后权重及检查点 ID。
- `POST /v1/towers/reconcile` -> 请求体包含 `window_start_ts`, `window_end_ts`, `samples`；返回五态等价对拍误差与结晶率残差摘要。
- `POST /v1/towers/retract` -> 请求体包含 `shard_tag` 与 `reason`；返回撤回结果及回滚恢复后的检查点快照。
