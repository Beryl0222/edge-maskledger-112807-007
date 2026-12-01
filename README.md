# 变长模型的可重放随机掩码与消耗归属

frames 的列为话段、视图、首帧逻辑号、有效帧数、填充到的帧数、随机分组。相同组的共享帧基于话段与全局帧号，channels 为同一个逻辑张量的通道序号。drop probability p 下结果为保留时 x/(1-p)，p=1 时有效值为零，p=0 时保留，填充不消耗随机身份。协议要求同一给定 64 位整数种子和逻辑身份重演可复现，具体位流方式由实现约定且需要自行记录版本。策略分组轴分别支持 frame 与 frame_channel。  组专属视图概率用于检查顶层分组存在冲突。训练步身份与作业尝试序号分别标识，复放同训练步骤和同概率版本时即使物理分片变更也保持统计位流。  slots_plans 的数字是组内保留帧数，可为零。超过有效帧并集时返回请求冲突。回填有效项按逻辑帧和通道，未选中的结果为零；仅共享掩码而值不同的两个视图各自保留张量贡献。

samples/capture.json 记录离线合成采集的布局、参数和到达顺序。其 tensors 字段列出了可读张量，张量文件按形状保存数值和负载摘要。

运行使用 Python 3.11 和 requirements.txt 锁定的 NumPy。若使用新环境，可先安装依赖。

```sh
python3 -m pip install -r requirements.txt
python3 -m materials
python3 -m unittest discover -s tests -v
```

materials 可读取这些输入，打印张量类型、维度、字节数。

## 可重放随机掩码算子（`maskops`）

仓库在采集协议之上提供了可直接进训练链路的 NumPy 算子包 `maskops/`，并提供
两个根级入口别名 `random_mask.py` 与 `mask.py`（三者导出同一套 API）。
它解决的核心问题是：**掩码决定只由「64 位种子 + 训练步身份 + 概率计划版本 +
策略域 + 词帧逻辑身份」决定**，与设备全局 RNG 序号、分片/设备分配、到达顺序、
重启和激活检查点无关；反传与 checkpoint 重演只持有紧凑凭据，按需重建掩码，
不把随机数或掩码存成历史副本。

位流版本固定为 `word-frame-mask/1`，构造约定记录在 `maskops/rng.py` 的
`BITSTREAM_RECORD` 与 `maskops/credentials.py` 中：上下文串经 SHA-256 取 8 字节
后做 SplitMix64 得到上下文键；每个逻辑身份的坐标 `(话段散列, 全局帧, 通道)` 经
三轮向量化 SplitMix64 混合出 64 位随机数；伯努利均匀量为 `(z>>11)/2^53`；
槽位模式按 `(score, 规范序号)` 升序取前 `k` 个，等价于并集上的等概率无放回
`k` 子集。作业尝试序号（attempt）只用于提交归属，**不进入位流**；槽位重试需要
更换排列时显式传 `nonce`。

运行：

```sh
python3 -m materials                 # 查看采集张量
python3 -m maskops.demo              # 用 samples/capture.json 走查 31 项语义检查
python3 -m maskops.demo --json       # 机器可读报告
python3 -m unittest discover -s tests -v
```

### 1. 独立伯努利掩码（异形小批）

```python
import numpy as np
from maskops import MaskOperator, SliceSpec, WorkspaceConfig

# frames 行 [话段, 视图, 首帧逻辑号, 有效帧数, 填充行数, 组] 直接构造布局
dry = SliceSpec("t1", "dry", first_frame=12, valid_len=4, rows=6,
                group="pair", channels=8, shard="device-0")
x = np.load("utt1.npy") if False else ...   # 形状必须是 (rows, channels) = (6, 8)

op = MaskOperator(seed=18446744073709547520,
                  workspace=WorkspaceConfig(rows_per_block=2, workspace_bytes=240))
out = op.independent(x, dry, probability=0.35, step_id=1, axes="frame")
out.output      # dropout 有效值：保留位为 x/(1-p)，丢弃位与填充行为 0（float32 保持 dtype）
out.mask        # bool，形状 (6, 8)；frame 轴整帧共享
out.broadcast_mask  # frame 轴形状 (6, 1) 的维度一广播掩码
out.credential  # MaskCredential：JSON 可序列化的可复放凭据（不含掩码数组）
out.report      # 消耗归属：consumed/kept/dropped 逻辑身份 + padding_unconsumed
```

边界语义：`p=0` 有效位置全保留、缩放系数 1；`p=1` 有效位置全丢弃、输出恒零
（不做除零）；`valid_len <= row < rows` 是扩充填充，不产生逻辑身份、不消耗
随机身份，默认输出零且掩码为 False。`axes="frame_channel"` 时身份为
`(话段, 帧, 通道)`，逐通道独立。

### 2. 同源切片共享掩码与概率计划版本

```python
from maskops import PlanRegistry

registry = PlanRegistry().add_rows(capture["plans"])  # [generation, scope, axes, p]
op = MaskOperator(seed, registry=registry)  # 也可 op.registry = registry
dry   = capture.spec_for_view("dry",   shard="device-0")
noisy = capture.spec_for_view("noisy", shard="device-1")

decision = op.bernoulli_group(
    step_id=1, plan_version=1, specs=[dry, noisy], axes="frame", attempt_no=1)
od = decision.outcome_for(dry, utt1)     # dry 行 2/3 对应全局帧 14/15
on = decision.outcome_for(noisy, utt2)    # noisy 行 0/1 对应同一重叠帧
# od.mask[2:4, 0] == on.mask[0:2, 0]：重叠帧共享同一掩码位与同一缩放系数
```

计划版本不可变地绑定到凭据：重传同一逻辑请求、计划 generation 变化或局部重分片，
都按凭据上的 `plan_version` 判定。gen2 的 `pair` 顶层 `p=0.0` 与视图专属
`pair:noisy p=0.62` 在重叠帧 14/15 上冲突，`bernoulli_group` 抛出
`GroupProbabilityConflict`，**整个 pair 组不签发、不对外确认**；独立组
`alone`（contrast 增强分支，`frame_channel p=0.38`）照常进入训练。冲突报告
可用 `check_group_probabilities(registry, 2, [dry, noisy], "frame")` 预先检查。

### 3. 固定帧槽预留（紧凑选中张量 + 回填身份）

```python
sess = op.slot_session(group="pair", k=3, axes="frame", step_id=1, plan_version=1)
sess.offer(dry)                 # 分片到达（只需布局；顺序任意）
trial = sess.preview()          # 试算：当前完整性修订下的 k 个槽
backfill = sess.prepare_backfill()
sess.offer(noisy)               # 完整性变化 -> 修订号变化
assert not trial.is_current(sess) and not backfill.is_current(sess)  # 同一修订决定共同失效
lease = sess.seal()             # 封存：不可变凭据 + 恰好 3 个并集身份（N=6，边际 0.5）

packed = lease.pack_view(dry, utt1)
packed.values    # 紧凑选中张量，形状 (选中且属于 dry 的帧数, 8)，已按 N/k=2 缩放
packed.slot_ids  # 与紧凑行一一对应的 LogicalId 回填身份
restored = lease.scatter_view(dry, packed.values)  # 回填成 (6,8)：选中行 x*2，其余为零
grad_in = lease.backward_view(dry, grad1)          # 显式反传：选中行 grad*2，填充行零
```

槽位从组内有效身份**并集**（按 `话段+全局帧` 去重）等概率无放回取恰好 `k` 个：
重叠帧只占一个组槽，先到分片不会降低后到帧的机会（交替到达顺序的统计测试见
`tests/test_maskops.py`）。`k=0` 合法（零槽、紧凑张量 `(0,C)`、回填全零）；
`k > N` 抛 `SlotRequestConflict(k, n_union)`（对应采集 `slots_plans` 的
`pair k=8 > 并集 6`）。`sess.retry_with_permutation(nonce=...)` 可签发新排列租约，
旧租约凭据仍可独立重演。

### 4. 凭据重演与显式反传

```python
text = decision.credential.to_json()          # 只持久化凭据（~KB 级，无掩码数组）
cred = MaskCredential.from_json(text)         # 重启/checkpoint 恢复
replayed = replay_credential_mask(cred, dry, utt1, op.workspace)
assert np.array_equal(replayed.output, od.output)   # 逐位一致，损失才可比较

grad_x = backward_credential(decision.credential, dry, grad_output, op.workspace)
# 前向 y = x * keep * gain（伯努利 gain=1/q；槽位 gain=N/k），反传同系数
```

### 5. 训练步/尝试账本与消耗归属

```python
ledger = UpdateLedger()
op = MaskOperator(seed, ledger=ledger, workspace=cfg)
# ... decision 自动登记凭据与身份使用 ...
ledger.commit_gradient(1, 1, cred_fp, shard="device-0", tensor_ref="gradient1")  # 部分梯度
ledger.cancel(1, 1)
ledger.submit(1, 1)            # 抛 AttemptCancelledError：已取消旧尝试不能提交完成
a2 = ledger.resend(1, plan_version=1, from_attempt=1)   # 新尝试序号 2
# 用 attempt_no=2 重跑同一 step+plan -> 位流/掩码与 attempt1 完全相同
ledger.commit_gradient(1, 2, cred2_fp, tensor_ref="gradient2")
ledger.submit(1, 2)
ledger.committed_attempt(1)    # == 2；旧 a1 的部分提交记录仍保留

summary = ledger.consumption(1, 1)
summary.consumed_valid_ids      # 实际进入掩码决定的有效逻辑身份
summary.retained_valid_ids      # 保留/选中的身份
summary.dropped_valid_ids       # 有效但被掩码的身份
summary.padding_unconsumed      # 只因扩充填充从未消费的物理位置 (view,row,nominal_frame)
ledger.identity_conflicts("round:step=1")   # 同轮同一身份绑定到不同决定 -> 冲突
```

同一物理分片随后被新计划版本占用时，旧凭据对象与反传结果不受影响（测试
`test_old_credential_survives_new_plan_same_shard` 与 demo 第 18 项锁定）。
账本只保存凭据 JSON 与归属记录，`ledger.stored_bytes()` 可核对其体量；
任何历史时刻都不保存随机数流或掩码的实体副本。

### 6. 设备块工作区

`WorkspaceConfig(rows_per_block=2, workspace_bytes=240)` 直接来自采集文件的
`rows_per_block`/`workspace_bytes`。前向与反传都经 `plan_blocks` 切块、逐块重建
PRF 与增益，块内临时估算字节不超过预算（单元素都超限时给出最小块并如实记账）；
`MaskOutcome.block_count` 与 `peak_block_bytes` 可观测。正式尺寸下建议按设备显存
调大预算与行块，frame 轴（整帧广播）是 ASR 主路径，`T~2000/C=80` 级别的
前向+反传在 NumPy 参考实现下为数十毫秒量级。

### API 索引

| 模块 | 主要内容 |
| --- | --- |
| `maskops.identity` | `LogicalId`、`SliceSpec`、`CellRef`、`PaddingPos`、`canonical_union`、`overlap_ids` |
| `maskops.rng` | `BITSTREAM_PROTOCOL`/`BITSTREAM_RECORD`、SplitMix64、上下文键、身份均匀量/排序分、`WorkspaceConfig`、`plan_blocks` |
| `maskops.plans` | `PlanEntry`/`PlanVersion`/`PlanRegistry`、`check_group_probabilities`、`GroupProbabilityConflict` |
| `maskops.credentials` | `MaskCredential`（JSON 往返、`decision_arrays`、`decision_binding`）、`ConsumptionReport`、`IdentityConflict` |
| `maskops.operator` | `MaskOperator`、`GroupDecision`、`SlotSession`/`SlotTrial`/`BackfillPlan`/`SlotLease`/`CompactSelection`、`MaskOutcome`、`apply_credential`、`backward_credential`、`apply_dropout`、`replay_*`、`SlotRequestConflict` |
| `maskops.ledger` | `UpdateLedger`（尝试生命周期、部分提交、消耗汇总、身份冲突） |
| `maskops.capture` | 读取 `samples/capture.json` 并构造 `SliceSpec`/张量/配置 |
| `maskops.demo` | `run_scenario()` 31 项端到端检查与 `python3 -m maskops.demo` |

`tests/test_maskops.py`（34 个契约/性质测试）与 `tests/test_capture_flow.py`
（采集样本端到端 4 个测试）覆盖：位流确定性与上下文敏感性、重启/重分片/分块
等价、共享掩码一致、p=0/1 与广播/填充语义、缩放与数值梯度核对、概率冲突隔离、
槽位精确 k 与边际均匀性（500 种子确定性序列）、到达顺序无关、修订失效联动、
紧凑打包/回填/反传公式、一次性 `reserve_slots` 入口、账本取消/重发/提交语义与
身份冲突判定、工作区切块约束、`mask`/`random_mask` 别名导出。连同仓库原有
`tests/test_materials.py`，`python3 -m unittest discover -s tests` 共 39 个测试。测试检查同一批样本的协议约定。
