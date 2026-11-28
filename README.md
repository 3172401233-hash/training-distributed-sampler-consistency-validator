# training-distributed-sampler-consistency-validator

分布式训练采样一致性校验器：验证分布式采样、rank 恢复和样本覆盖。

## 背景

分布式训练中每个 rank 从同一数据集采样，但随机种子的派生方式可能不同
（例如有的进程用 `seed + epoch`，有的用 `seed + rank`）。当某个 rank
重启后，如果它派生种子的方式发生变化，其采样序列就会改变：一个 epoch
中部分样本被重复采样，另一部分样本从未出现。本工具重放各 rank 的
“应有”确定性采样序列，与记录到的采样事件对比，计算全局样本覆盖与
重复情况，并给出恢复计划。

## 重要说明：不读取真实数据集

**本工具从不读取真实数据集。** 数据集被抽象为 `dataset_size` 个整数索引
（`0 .. dataset_size-1`），所有输入都是合成事件对象（采样、rank 失败、
rank 重启、world size 变更、补充采样、checkpoint 恢复）。校验器只比较
索引序列，不打开任何文件、不加载任何样本内容。

## 功能

- 确定性种子派生：`derive_seed(base_seed, epoch, rank, shard)` 基于
  SHA-256，跨进程/跨平台稳定（不依赖被加盐的内置 `hash`）。
- 期望序列建模：数据集按 world size 跨 rank 交错分片（strided shard），
  每个 rank 用派生种子 shuffle 自己的分片。
- 覆盖分析 `coverage(epoch)`：输出缺失样本、重复样本（含重复次数）、
  每个 rank 的采样数、以及每个 rank 实际序列与期望序列的首个分叉点。
- 故障处理：`RankFailedEvent` 将 rank 标记为死亡，`RankRestartEvent`
  将其标记为存活；重启时可用 `new_seed` 记录实际派生的种子。
- 动态 world size：`WorldSizeChangeEvent` 从指定 epoch 起重新分片；
  历史 epoch 仍按当时的 world size 校验。
- Checkpoint 恢复：`checkpoint()` / `checkpoint_json()` 序列化全部状态，
  `restore(..., new_world_size=...)` 支持弹性恢复（以新的 world size
  继续训练）。
- 恢复计划 `recovery_plan(epoch)`：把缺失样本轮询分配给存活 rank 生成
  补充采样（backfill）任务，并列出重复样本与建议重启的 rank。

## 用法

```python
from sampler_validator import (
    SamplerConsistencyValidator, SampleEvent, RankFailedEvent,
    RankRestartEvent, WorldSizeChangeEvent, BackfillEvent,
)

v = SamplerConsistencyValidator(dataset_size=100, world_size=4, base_seed=7)

# 记录采样事件（实际系统中由训练进程上报）
v.record(SampleEvent(rank=0, epoch=0, index=42, seq=0))
v.record(RankFailedEvent(rank=1, epoch=0, step=10))
v.record(RankRestartEvent(rank=1, epoch=0, step=10, new_seed=12345))

report = v.coverage(0)
print(report.missing)      # 缺失样本索引
print(report.duplicates)   # {样本索引: 额外重复次数}
print(report.divergences)  # 每个 rank 与期望序列的首个分叉点

plan = v.recovery_plan(0)
print(plan.backfill_tasks)       # 缺失样本 -> 存活 rank 的补充采样任务
print(plan.restart_recommended)  # 建议用规范种子重启的 rank

# checkpoint / 弹性恢复
state = v.checkpoint_json()
v2 = SamplerConsistencyValidator.restore_json(state)  # 原样恢复
v3 = SamplerConsistencyValidator.restore(
    v.checkpoint(), new_world_size=2, restore_epoch=1  # 弹性缩容恢复
)
```

## 运行测试

```bash
python -m unittest
```

测试覆盖：rank 重启导致序列变化（缺失 + 重复 + 分叉点定位）、
rank 失败与存活性、补充采样闭合覆盖缺口、world size 扩缩容重新分片、
epoch 切换（各 epoch 独立统计、序列随 epoch 改变）、checkpoint 恢复
（含以新 world size 弹性恢复并重新生成恢复计划）。

## 兼容性

代码按 Python 3.8.2 语法编写（使用 `typing` 泛型、无 3.9+ 语法），
并通过了 3.8 语法的 `ast.parse(feature_version=(3, 8))` 校验。

## 目录结构

- `sampler_validator/events.py` — 事件类型定义
- `sampler_validator/validator.py` — 校验器核心逻辑
- `tests/test_sampler_validator.py` — 单元测试
