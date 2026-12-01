"""概率计划版本、作用域解析与共享组冲突检查。

计划行形如 ``[generation, scope, axes, probability]``：

* ``scope == "pair"`` 是顶层共享组概率，对组内所有视图生效；
* ``scope == "pair:noisy"`` 是组内某个视图（分支）的专属概率；
* 版本（generation）变化意味着掩码策略版本变化，凭据按版本判定使用与保留。

冲突规则：同一逻辑身份被共享组内两个或更多切片包含时，各切片按自己的计划
解析出的概率必须一致；不一致则整个共享组判定为冲突、不得对外确认
（独立组不受影响，仍可进入训练）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .identity import SUPPORTED_AXES, LogicalId, SliceSpec, canonical_union


class PlanError(ValueError):
    """概率计划相关错误基类。"""


class MissingPlanError(PlanError):
    """某版本下找不到组/视图作用域的概率计划。"""


class PlanAxisMismatchError(PlanError):
    """计划声明的策略轴与请求的策略轴不一致。"""


@dataclass(frozen=True)
class PlanEntry:
    generation: int
    scope: str
    axes: str
    probability: float

    def __post_init__(self) -> None:
        if not isinstance(self.generation, int) or isinstance(self.generation, bool):
            raise PlanError("计划版本 generation 必须是整数")
        if ":" in self.scope:
            group, view = self.scope.split(":", 1)
            if not group or not view:
                raise PlanError(f"非法作用域 {self.scope!r}")
        if self.axes not in SUPPORTED_AXES:
            raise PlanError(f"非法策略轴 {self.axes!r}")
        p = float(self.probability)
        if not (0.0 <= p <= 1.0):
            raise PlanError(f"概率必须在 [0,1]，收到 {p}")
        object.__setattr__(self, "probability", p)

    @property
    def group(self) -> str:
        return self.scope.split(":", 1)[0]

    @property
    def view(self) -> str | None:
        return self.scope.split(":", 1)[1] if ":" in self.scope else None

    @classmethod
    def from_row(cls, row: list) -> "PlanEntry":
        generation, scope, axes, probability = row
        return cls(int(generation), str(scope), str(axes), float(probability))


@dataclass
class PlanVersion:
    """一个概率计划版本（generation）下的全部作用域条目。"""

    generation: int
    entries: dict[str, PlanEntry] = field(default_factory=dict)

    def add(self, entry: PlanEntry) -> "PlanVersion":
        if entry.generation != self.generation:
            raise PlanError(
                f"条目版本 {entry.generation} 与 PlanVersion {self.generation} 不一致"
            )
        self.entries[entry.scope] = entry
        return self

    def resolve(self, group: str, view: str | None = None) -> PlanEntry | None:
        """视图专属作用域优先，否则回落到顶层组作用域。"""
        if view is not None:
            specific = self.entries.get(f"{group}:{view}")
            if specific is not None:
                return specific
        return self.entries.get(group)

    def retention(self, group: str, view: str | None = None) -> float | None:
        entry = self.resolve(group, view)
        return None if entry is None else 1.0 - entry.probability


class PlanRegistry:
    """按计划版本管理概率计划；凭据绑定具体版本，旧版本永不被新版本覆盖。"""

    def __init__(self) -> None:
        self._versions: dict[int, PlanVersion] = {}

    def add(self, entry: PlanEntry) -> PlanVersion:
        version = self._versions.get(entry.generation)
        if version is None:
            version = PlanVersion(entry.generation)
            self._versions[entry.generation] = version
        version.add(entry)
        return version

    def add_rows(self, rows) -> "PlanRegistry":
        for row in rows:
            self.add(PlanEntry.from_row(row))
        return self

    def version(self, generation: int) -> PlanVersion:
        try:
            return self._versions[int(generation)]
        except KeyError as exc:
            raise MissingPlanError(f"未知概率计划版本 {generation}") from exc

    def generations(self) -> tuple[int, ...]:
        return tuple(sorted(self._versions))

    def resolve_entry(self, generation: int, group: str, view: str | None) -> PlanEntry:
        entry = self.version(generation).resolve(group, view)
        if entry is None:
            raise MissingPlanError(
                f"计划版本 {generation} 缺少作用域 {group!r}"
                + (f":{view!r}" if view else "")
            )
        return entry


@dataclass(frozen=True)
class ProbabilityConflict:
    """同一逻辑身份在共享组内收到的冲突概率。"""

    ident: LogicalId
    group: str
    contributions: dict[str, float]  # view -> 该切片解析到的 drop probability


@dataclass
class GroupProbabilityReport:
    group: str
    plan_version: int
    axes: str
    consistent: bool
    conflicts: tuple[ProbabilityConflict, ...]
    #: view -> {逻辑身份: drop probability}
    per_slice_probability: dict[str, dict[LogicalId, float]]

    def raise_if_conflict(self) -> None:
        if not self.consistent:
            raise GroupProbabilityConflict(self)


class GroupProbabilityConflict(PlanError):
    """共享组存在概率冲突，整组不得对外确认。"""

    def __init__(self, report: GroupProbabilityReport):
        self.report = report
        ids = ", ".join(
            f"{c.ident.domain_key()}<-{c.contributions}" for c in report.conflicts
        )
        super().__init__(
            f"共享组 {report.group}@plan{report.plan_version} 存在冲突概率: {ids}"
        )


def resolve_slice_probabilities(
    registry: PlanRegistry,
    plan_version: int,
    spec: SliceSpec,
    axes: str,
) -> tuple[PlanEntry, dict[LogicalId, float]]:
    """解析单个分片在某计划版本下每个逻辑身份适用的 drop probability。"""
    entry = registry.resolve_entry(plan_version, spec.group, spec.view)
    if entry.axes != axes:
        raise PlanAxisMismatchError(
            f"分片 {spec.view} 的计划轴为 {entry.axes!r}，请求轴为 {axes!r}"
        )
    probabilities = {ident: entry.probability for ident in spec.logical_ids(axes)}
    return entry, probabilities


def check_group_probabilities(
    registry: PlanRegistry,
    plan_version: int,
    specs: list[SliceSpec] | tuple[SliceSpec, ...],
    axes: str,
    *,
    group: str | None = None,
) -> GroupProbabilityReport:
    """汇总组内各切片的概率解析并检查同一逻辑身份的冲突。

    只检查属于同一 ``group`` 的分片；``group`` 可显式指定，默认取首个分片的组。
    """
    specs = tuple(specs)
    if not specs:
        raise PlanError("至少需要一个分片才能检查组概率")
    group_id = group or specs[0].group
    members = [s for s in specs if s.group == group_id]
    if not members:
        raise PlanError(f"没有属于共享组 {group_id!r} 的分片")

    per_slice: dict[str, dict[LogicalId, float]] = {}
    for spec in members:
        _, probs = resolve_slice_probabilities(registry, plan_version, spec, axes)
        if spec.view in per_slice:
            raise PlanError(f"同一视图 {spec.view!r} 在组 {group_id!r} 中重复提供")
        per_slice[spec.view] = probs

    union = canonical_union(members, axes)
    conflicts: list[ProbabilityConflict] = []
    for ident in union:
        contributions = {
            view: probs[ident]
            for view, probs in per_slice.items()
            if ident in probs
        }
        if len(set(contributions.values())) > 1:
            conflicts.append(
                ProbabilityConflict(ident=ident, group=group_id, contributions=contributions)
            )
    return GroupProbabilityReport(
        group=group_id,
        plan_version=int(plan_version),
        axes=axes,
        consistent=not conflicts,
        conflicts=tuple(conflicts),
        per_slice_probability=per_slice,
    )
