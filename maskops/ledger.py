"""逻辑更新、作业尝试、部分梯度提交与消耗归属账本。

关键不变量：

* 训练步身份（``step_id``）与作业尝试序号（``attempt_no``）分别标识；
* 取消（cancel）后的尝试不能再提交；重发产生新的尝试序号，新尝试不会把
  旧尝试的部分梯度提交当作自己的完成；
* 凭据一旦登记即不可变，旧反传始终用自己的凭据重建掩码，即使同一物理分片
  随后被新计划版本占用；
* 账本只保存凭据与归属记录（紧凑元数据），不保存任何掩码/随机数历史副本；
* 同一轮内同一逻辑随机身份若被绑定到不同凭据决定，报告身份冲突。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .credentials import (
    ConsumptionReport,
    IdentityConflict,
    IdentityUsage,
    MaskCredential,
)
from .identity import LogicalId

STATUS_ACTIVE = "active"
STATUS_CANCELLED = "cancelled"
STATUS_COMPLETED = "completed"


class LedgerError(RuntimeError):
    """账本状态错误基类。"""


class AttemptCancelledError(LedgerError):
    """对已取消尝试执行提交/完成操作。"""


class UnknownAttemptError(LedgerError):
    """引用了不存在的 (step, attempt)。"""


@dataclass
class PartialCommit:
    """一次逻辑更新中某个分片/某份梯度的部分提交。"""

    seq: int
    step_id: object
    attempt_no: int
    credential_fingerprint: str
    shard: str | None
    tensor_ref: str | None
    note: str | None = None


@dataclass
class AttemptRecord:
    step_id: object
    attempt_no: int
    plan_version: object
    status: str = STATUS_ACTIVE
    credential_fingerprints: list[str] = field(default_factory=list)
    partial_commits: list[PartialCommit] = field(default_factory=list)
    reports: list[ConsumptionReport] = field(default_factory=list)
    created_order: int = 0

    @property
    def key(self) -> tuple[object, int]:
        return (self.step_id, self.attempt_no)


@dataclass
class ConsumptionSummary:
    step_id: object
    attempt_no: int
    status: str
    credential_fingerprints: tuple[str, ...]
    consumed_valid_ids: tuple[LogicalId, ...]
    retained_valid_ids: tuple[LogicalId, ...]
    dropped_valid_ids: tuple[LogicalId, ...]
    padding_unconsumed: tuple[dict, ...]
    partial_commits: tuple[PartialCommit, ...]


class UpdateLedger:
    """内存账本（可序列化其凭据；进程重启后可从凭据 JSON 重建索引）。"""

    def __init__(self) -> None:
        self._attempts: dict[tuple[object, int], AttemptRecord] = {}
        self._credentials: dict[str, MaskCredential] = {}
        self._usage: dict[str, list[IdentityUsage]] = {}
        self._commit_seq = 0
        self._attempt_seq = 0

    # ---------- 尝试生命周期 ----------

    def begin_attempt(self, step_id: object, attempt_no: int, plan_version: object) -> AttemptRecord:
        key = (step_id, int(attempt_no))
        if key in self._attempts:
            raise LedgerError(f"尝试 {key} 已存在；重发请使用新的 attempt_no")
        self._attempt_seq += 1
        record = AttemptRecord(
            step_id=step_id,
            attempt_no=int(attempt_no),
            plan_version=plan_version,
            created_order=self._attempt_seq,
        )
        self._attempts[key] = record
        return record

    def get_attempt(self, step_id: object, attempt_no: int) -> AttemptRecord:
        try:
            return self._attempts[(step_id, int(attempt_no))]
        except KeyError as exc:
            raise UnknownAttemptError(f"未知尝试 step={step_id} attempt={attempt_no}") from exc

    def get_or_create_attempt(self, step_id: object, attempt_no: int, plan_version: object) -> AttemptRecord:
        key = (step_id, int(attempt_no))
        return self._attempts.get(key) or self.begin_attempt(step_id, attempt_no, plan_version)

    def cancel(self, step_id: object, attempt_no: int) -> AttemptRecord:
        record = self.get_attempt(step_id, attempt_no)
        record.status = STATUS_CANCELLED
        return record

    def submit(self, step_id: object, attempt_no: int) -> AttemptRecord:
        """调度提交整个逻辑更新的该尝试；已取消尝试一律拒绝。"""
        record = self.get_attempt(step_id, attempt_no)
        if record.status == STATUS_CANCELLED:
            raise AttemptCancelledError(
                f"step={step_id} attempt={attempt_no} 已取消，不能作为提交完成；"
                "请使用重发后的新尝试序号"
            )
        record.status = STATUS_COMPLETED
        return record

    def complete(self, step_id: object, attempt_no: int) -> AttemptRecord:
        return self.submit(step_id, attempt_no)

    def resend(self, step_id: object, plan_version: object, *, from_attempt: int | None = None) -> AttemptRecord:
        """取消后重发：分配该 step 下一个新的尝试序号。

        若提供 ``from_attempt`` 且其仍为 active，先将其取消（模拟旧尝试被撤回）。
        """
        if from_attempt is not None:
            old = self._attempts.get((step_id, int(from_attempt)))
            if old is not None and old.status != STATUS_CANCELLED:
                old.status = STATUS_CANCELLED
        next_no = max((a.attempt_no for a in self._attempts.values() if a.step_id == step_id),
                      default=0) + 1
        return self.begin_attempt(step_id, next_no, plan_version)

    def committed_attempt(self, step_id: object) -> int | None:
        """该训练步最近一个完成提交的尝试序号；取消/部分提交不计为完成。"""
        completed = [
            a.attempt_no for a in self._attempts.values()
            if a.step_id == step_id and a.status == STATUS_COMPLETED
        ]
        return max(completed) if completed else None

    def attempts_of(self, step_id: object) -> tuple[AttemptRecord, ...]:
        return tuple(sorted(
            (a for a in self._attempts.values() if a.step_id == step_id),
            key=lambda a: a.attempt_no,
        ))

    # ---------- 凭据与消耗 ----------

    def attach_credential(
        self,
        credential: MaskCredential,
        *,
        shard: str | None = None,
        round_id: str | None = None,
    ) -> MaskCredential:
        """登记不可变凭据，并把其身份使用写入本轮冲突检测索引。"""
        fp = credential.fingerprint()
        self._credentials[fp] = credential
        record = self.get_or_create_attempt(
            credential.step_id, credential.attempt_no, credential.plan_version
        )
        if fp not in record.credential_fingerprints:
            record.credential_fingerprints.append(fp)

        round_id = round_id or f"round:step={credential.step_id}"
        usage_list = self._usage.setdefault(round_id, [])
        binding = credential.decision_binding()
        existing = {(u.ident, u.credential_fingerprint) for u in usage_list}
        for ident in credential.atoms:
            pair = (ident, fp)
            if pair in existing:
                continue
            usage_list.append(IdentityUsage(
                round_id=round_id,
                ident=ident,
                credential_fingerprint=fp,
                binding=binding,
                step_id=credential.step_id,
                attempt_no=credential.attempt_no,
                plan_version=credential.plan_version,
                mode=credential.mode,
                decision_id=credential.decision_id,
                shard=shard,
            ))
        return credential

    def note_outcome(self, report: ConsumptionReport) -> None:
        record = self.get_or_create_attempt(report.step_id, report.attempt_no, report.plan_version)
        record.reports.append(report)

    def get_credential(self, fingerprint: str) -> MaskCredential:
        return self._credentials[fingerprint]

    def credential_count(self) -> int:
        return len(self._credentials)

    def stored_bytes(self) -> int:
        """账本持久化/内存占用估算：只含凭据 JSON 与归属记录，无掩码数组。"""
        total = 0
        for cred in self._credentials.values():
            total += len(cred.to_json().encode("utf-8"))
        for record in self._attempts.values():
            total += len(str(record).encode("utf-8"))
        return total

    # ---------- 部分梯度提交 ----------

    def commit_gradient(
        self,
        step_id: object,
        attempt_no: int,
        credential_fingerprint: str,
        *,
        shard: str | None = None,
        tensor_ref: str | None = None,
        note: str | None = None,
    ) -> PartialCommit:
        """提交某分片的一部分梯度（旧反传凭据必须已登记）。

        已取消尝试的提交被拒绝；部分提交不改变尝试的完成状态。
        """
        record = self.get_attempt(step_id, attempt_no)
        if record.status == STATUS_CANCELLED:
            raise AttemptCancelledError(
                f"step={step_id} attempt={attempt_no} 已取消，其梯度提交被拒绝"
            )
        if credential_fingerprint not in self._credentials:
            raise KeyError(f"凭据 {credential_fingerprint} 未登记，不能据此提交梯度")
        self._commit_seq += 1
        commit = PartialCommit(
            seq=self._commit_seq,
            step_id=step_id,
            attempt_no=int(attempt_no),
            credential_fingerprint=credential_fingerprint,
            shard=shard,
            tensor_ref=tensor_ref,
            note=note,
        )
        record.partial_commits.append(commit)
        return commit

    def partial_commits(self, step_id: object, attempt_no: int | None = None) -> tuple[PartialCommit, ...]:
        records = self.attempts_of(step_id)
        if attempt_no is not None:
            records = [self.get_attempt(step_id, attempt_no)]
        return tuple(c for r in records for c in r.partial_commits)

    # ---------- 消耗查询与身份冲突 ----------

    def consumption(self, step_id: object, attempt_no: int) -> ConsumptionSummary:
        record = self.get_attempt(step_id, attempt_no)
        consumed: set[LogicalId] = set()
        retained: set[LogicalId] = set()
        for fp in record.credential_fingerprints:
            cred = self._credentials[fp]
            consumed.update(cred.atoms)
            keep, _ = cred.decision_arrays()
            retained.update(atom for atom, flag in zip(cred.atoms, keep) if flag)
        padding: list[dict] = []
        for report in record.reports:
            for pos in report.padding_positions:
                padding.append(
                    {"view": pos.view, "row": pos.row, "nominal_frame": pos.nominal_frame}
                )
        return ConsumptionSummary(
            step_id=step_id,
            attempt_no=attempt_no,
            status=record.status,
            credential_fingerprints=tuple(record.credential_fingerprints),
            consumed_valid_ids=tuple(sorted(consumed)),
            retained_valid_ids=tuple(sorted(retained)),
            dropped_valid_ids=tuple(sorted(consumed - retained)),
            padding_unconsumed=tuple(padding),
            partial_commits=tuple(record.partial_commits),
        )

    def identity_conflicts(self, round_id: str) -> tuple[IdentityConflict, ...]:
        """扫描某一轮内同一逻辑身份被绑定到不同掩码决定的冲突。

        判据是**决定绑定**（位流上下文 + 概率/选择），与作业尝试序号无关：
        同一步骤同一计划版本的重发重演绑定相同，不算冲突；同一身份在同一轮
        被两个不同计划/nonce/选择的决定消费才报告。同一凭据的重复登记已去重。
        """
        grouped: dict[LogicalId, list[IdentityUsage]] = {}
        for usage in self._usage.get(round_id, []):
            grouped.setdefault(usage.ident, []).append(usage)
        conflicts: list[IdentityConflict] = []
        for ident, usages in grouped.items():
            distinct_bindings = {u.binding for u in usages}
            if len(distinct_bindings) > 1:
                conflicts.append(IdentityConflict(ident=ident, round_id=round_id, usages=tuple(usages)))
        return tuple(sorted(conflicts, key=lambda c: c.ident.domain_key()))

    def rounds(self) -> tuple[str, ...]:
        return tuple(sorted(self._usage))
