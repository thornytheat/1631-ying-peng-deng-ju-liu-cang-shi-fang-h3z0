"""当班补测名单：以席位归属（而非估分波动）决定补测名额。"""

from collections import Counter
from math import isfinite

from ..engine import plan
from ..lighting_holds.book import number, observation as parse_observation
from ..settings import FIELD_BOUNDS
from .contracts import (
    JointImpact,
    RetestApplication,
    RetestImpact,
    RetestRecord,
    RetestRejection,
    RetestRoster,
    RosterEntry,
)
from .domain import (
    build_probes,
    can_finish_before_pickup,
    cutoff_day,
    is_late,
    joint_probes,
    patched_packet,
    within_allowed_range,
)

# 单笔试探组合上限：缺项过多时枚举空间爆炸，转人工决定补测顺序。
MAX_SINGLE_PROBES = 81
MAX_JOINT_AXES = 4
DEFAULT_SLOT_BUDGET = 8


def _allocation_ids(delivery) -> frozenset[str]:
    return frozenset(
        row["case_id"]
        for row in delivery.body["decisions"]
        if row["status"] == "allocated"
    )


def _estimate_map(delivery) -> dict[str, float]:
    return {row["case_id"]: row["estimate"] for row in delivery.body["decisions"]}


def _flips(before: frozenset[str], after: frozenset[str]) -> tuple[str, ...]:
    return tuple(sorted(before.symmetric_difference(after)))


def _lookup_observation(packet: dict, case_id: str):
    for row in packet["observations"]:
        if isinstance(row, dict) and row.get("case_id") == case_id:
            return parse_observation(row)
    raise KeyError(case_id)


class Counterfactual:
    """在同一档案上做补测试探；训练冻结仍由 plan 内部保证，当班样本不进历史。"""

    def __init__(self, packet, as_of, capacity):
        self.packet = packet
        self.as_of = as_of
        self.capacity = capacity
        self.baseline = plan(packet, as_of=as_of, capacity=capacity)
        self.base_seats = _allocation_ids(self.baseline)
        self.base_estimate = _estimate_map(self.baseline)
        self._cache: dict[tuple, object] = {}

    def evaluate(self, patches: dict[str, dict[str, float]]):
        key = tuple(
            (case_id, tuple(sorted(values.items())))
            for case_id, values in sorted(patches.items())
        )
        if key not in self._cache:
            self._cache[key] = plan(
                patched_packet(self.packet, patches),
                as_of=self.as_of,
                capacity=self.capacity,
            )
        return self._cache[key]


def _impact_for_case(counter: Counterfactual, case_id: str, missing: tuple[str, ...]):
    record = next(
        row for row in counter.baseline.body["decisions"] if row["case_id"] == case_id
    )
    # 合同锁和套件限制照旧：锁死单不占补测名额（补测非锁定字段也解不开锁）。
    sealed_lock = record["status"] == "held"
    probes = build_probes(missing)
    if len(probes) > MAX_SINGLE_PROBES:
        return (
            RetestImpact(case_id, missing, len(probes), False, (), 0.0, 0.0, sealed_lock),
            False,
        )
    changes = False
    flips: set[str] = set()
    deltas = []
    for probe in probes:
        trial = counter.evaluate({case_id: probe.values})
        seats = _allocation_ids(trial)
        if seats != counter.base_seats:
            changes = True
            flips.update(_flips(counter.base_seats, seats))
        estimate = _estimate_map(trial).get(case_id)
        if estimate is not None and isfinite(estimate):
            deltas.append(abs(estimate - counter.base_estimate[case_id]))
    swing = (max(deltas) - min(deltas)) if deltas else 0.0
    impact = RetestImpact(
        case_id,
        missing,
        len(probes),
        changes,
        tuple(sorted(flips)),
        round(min(deltas), 7) if deltas else 0.0,
        round(swing, 7),
        sealed_lock,
    )
    return impact, True


def _joint_impact(
    counter: Counterfactual,
    members: tuple[str, ...],
    missing_map: dict[str, tuple[str, ...]],
):
    cases = {case_id: missing_map[case_id] for case_id in members}
    axes = sum(len(fields) for fields in cases.values())
    if axes > MAX_JOINT_AXES:
        return JointImpact(members, False, (), "AXES_TOO_MANY")
    probes = joint_probes(cases)
    changes = False
    flips: set[str] = set()
    hit_label = ""
    for probe in probes:
        trial = counter.evaluate(probe.values)
        seats = _allocation_ids(trial)
        if seats != counter.base_seats:
            changes = True
            flips.update(_flips(counter.base_seats, seats))
            if not hit_label:
                hit_label = probe.label
    return JointImpact(members, changes, tuple(sorted(flips)), hit_label)


def build_roster(
    packet: dict,
    *,
    as_of: int,
    capacity: int,
    slot_budget: int = DEFAULT_SLOT_BUDGET,
) -> RetestRoster:
    """从催确认试算排出当班补测名单。"""
    if type(slot_budget) is not int or not 0 <= slot_budget <= 100:
        raise ValueError("补测名额必须是 0 至 100 的整数")
    counter = Counterfactual(packet, as_of, capacity)
    candidate_ids = [row["case_id"] for row in counter.baseline.body["decisions"]]
    visible = {}
    for row in packet["observations"]:
        if isinstance(row, dict) and isinstance(row.get("measurements"), dict):
            visible[row["case_id"]] = row

    impacts = []
    missing_map: dict[str, tuple[str, ...]] = {}
    not_testable = []
    for case_id in candidate_ids:
        source = visible[case_id]
        missing = tuple(
            key for key, value in source["measurements"].items() if value is None
        )
        observation = _lookup_observation(packet, case_id)
        # 取灯前能补测的单有限：过了取灯时点的单不进名单。
        if not can_finish_before_pickup(observation, as_of):
            not_testable.append(case_id)
            continue
        if not missing:
            # 没有缺项就没有可补测的测量，不占补测名额。
            continue
        impact, enumerable = _impact_for_case(counter, case_id, missing)
        missing_map[case_id] = missing
        if not enumerable:
            not_testable.append(case_id)
        impacts.append(impact)

    single_effective = {item.case_id for item in impacts if item.changes_seat}
    # 缺项在允许范围里怎么填都不影响分派的单，不占补测名额。
    inert = tuple(
        sorted(
            item.case_id
            for item in impacts
            if not item.changes_seat
            and not item.sealed_lock
            and item.case_id not in not_testable
        )
    )
    # 两笔单单独补测都换不了席位、合起来却可能换时，名单也要考虑这组单。
    pair_candidates = [
        case_id
        for case_id in missing_map
        if case_id not in single_effective
        and case_id not in not_testable
        and not next(item for item in impacts if item.case_id == case_id).sealed_lock
    ]
    joint_groups = []
    for index, left in enumerate(pair_candidates):
        for right in pair_candidates[index + 1 :]:
            joint = _joint_impact(counter, (left, right), missing_map)
            if joint.changes_seat:
                joint_groups.append(joint)
    joint_groups.sort(key=lambda group: group.members)

    entries = []
    ranked_single = sorted(
        (item for item in impacts if item.changes_seat),
        key=lambda item: (-item.max_score_delta, item.case_id),
    )
    slots_used = 0
    for item in ranked_single:
        if slots_used >= slot_budget:
            break
        entries.append(
            RosterEntry(
                item.case_id, item.missing, "SINGLE_FLIP", item.flips,
                item.max_score_delta, 1,
            )
        )
        slots_used += 1
    chosen = {entry.case_id for entry in entries}
    for group in joint_groups:
        if slots_used + len(group.members) > slot_budget:
            continue
        if any(member in chosen for member in group.members):
            continue
        for member in group.members:
            entries.append(
                RosterEntry(
                    member, missing_map[member], "JOINT_FLIP", group.flips, 0.0, 1
                )
            )
            chosen.add(member)
            slots_used += 1

    return RetestRoster(
        as_of=as_of,
        cutoff_day=cutoff_day(as_of),
        capacity=capacity,
        slot_budget=slot_budget,
        slots_used=slots_used,
        entries=tuple(entries),
        joint_groups=tuple(joint_groups),
        impacts=tuple(sorted(impacts, key=lambda item: item.case_id)),
        inert_cases=inert,
        not_testable=tuple(sorted(set(not_testable))),
        rejections=(),
    )


def parse_retest_records(rows: list, packet: dict, as_of: int):
    """校验补测回执：字段、范围、时点逐一裁决，晚到记录隔离不参与重算。"""
    if not isinstance(rows, list) or len(rows) > 2_500:
        raise ValueError("补测记录须为列表，最多 2500 条")
    visible = {
        row.get("case_id"): row
        for row in packet["observations"]
        if isinstance(row, dict)
    }
    rejection_counts = Counter()
    accepted = []
    late = []
    # 同一单据可能收到多份补测回执：以首份有效回执为准，重复审计、异值隔离。
    accepted_by_case: dict[str, RetestRecord] = {}
    late_by_case: dict[str, RetestRecord] = {}
    for row in rows:
        case_id = row.get("case_id") if isinstance(row, dict) else None
        if not isinstance(case_id, str) or case_id not in visible:
            rejection_counts[
                ("UNKNOWN_CASE", str(case_id)[:44], "补测单据不在本次档案")
            ] += 1
            continue
        try:
            arrived = row["arrived"]
            if type(arrived) is not int or not 1 <= arrived <= 36_500:
                raise ValueError("补测入账日须为合法整数日")
            readings = row["readings"]
            if not isinstance(readings, dict) or not readings:
                raise ValueError("补测测量不能为空")
            unknown = set(readings) - FIELD_BOUNDS.keys()
            if unknown:
                raise ValueError(f"未知测量字段 {sorted(unknown)}")
            source = visible[case_id]
            if not isinstance(source.get("measurements"), dict):
                raise ValueError("源单据缺少测量档案")
            parsed = {}
            for field, raw in readings.items():
                value = number(raw, field)
                if not within_allowed_range(field, value):
                    low, high = FIELD_BOUNDS[field]
                    raise ValueError(f"{field} 超出设备计量范围 [{low}, {high}]")
                if source["measurements"].get(field) is not None:
                    raise ValueError(f"{field} 已有测量，补测只接受缺项回填")
                parsed[field] = value
        except (KeyError, ValueError) as exc:
            rejection_counts[("INVALID", str(case_id)[:44], str(exc))] += 1
            continue
        record = RetestRecord(case_id, arrived, parsed)
        observation = _lookup_observation(packet, case_id)
        if arrived < observation.day:
            rejection_counts[
                ("INVALID", case_id, "补测入账日早于单据发生日，时间不成立")
            ] += 1
            continue
        late_flag = is_late(observation, arrived, as_of)
        bucket = late_by_case if late_flag else accepted_by_case
        if case_id in bucket:
            previous = bucket[case_id]
            if previous.readings == parsed and previous.arrived == arrived:
                rejection_counts[
                    ("EXACT_REPLAY", case_id, "相同补测回执重送")
                ] += 1
            else:
                rejection_counts[
                    ("REVISION_CONFLICT", case_id, "同一单据收到相互矛盾的补测值")
                ] += 1
            continue
        if case_id in (accepted_by_case if late_flag else late_by_case):
            # 同一单据的另一份回执已按时点入账，后续跨时点回执不再重复分派。
            rejection_counts[
                ("EXACT_REPLAY", case_id, "同一单据已有生效回执，跨时点回执隔离")
            ] += 1
            continue
        if late_flag:
            late.append(record)
            late_by_case[case_id] = record
            rejection_counts[
                ("AFTER_PICKUP", case_id, "补测晚于取灯时点，按补测前数据分派")
            ] += 1
        else:
            accepted.append(record)
            accepted_by_case[case_id] = record
    rejections = tuple(
        RetestRejection(code, case_id, detail, occurrences=count)
        for (code, case_id, detail), count in sorted(rejection_counts.items())
    )
    return accepted, tuple(late), rejections


def apply_retests(
    packet: dict,
    records: list,
    *,
    as_of: int,
    capacity: int,
) -> RetestApplication:
    """收到及时的补测结果就重算取消估分和席位；晚到单沿用补测前分派。"""
    baseline = plan(packet, as_of=as_of, capacity=capacity)
    accepted, late, rejections = parse_retest_records(records, packet, as_of)
    if not accepted:
        return RetestApplication(
            as_of=as_of,
            cutoff_day=cutoff_day(as_of),
            accepted=(),
            late=late,
            rejections=rejections,
            baseline_run_id=baseline.digest,
            rerun_run_id=None,
            seat_changes=(),
            report=None,
        )
    patches: dict[str, dict[str, float]] = {}
    for record in accepted:
        patches.setdefault(record.case_id, {}).update(record.readings)
    # 重算走完整 plan 管线：训练冻结日不变，当班补测样本不会泄漏进历史训练。
    rerun = plan(patched_packet(packet, patches), as_of=as_of, capacity=capacity)
    before = {row["case_id"]: row for row in baseline.body["decisions"]}
    after = {row["case_id"]: row for row in rerun.body["decisions"]}
    changes = []
    for case_id in sorted(before.keys() | after.keys()):
        old, new = before.get(case_id), after.get(case_id)
        if old is None or new is None or old["status"] != new["status"]:
            changes.append(
                {
                    "case_id": case_id,
                    "before": old["status"] if old else None,
                    "after": new["status"] if new else None,
                    "estimate_before": old["estimate"] if old else None,
                    "estimate_after": new["estimate"] if new else None,
                }
            )
    return RetestApplication(
        as_of=as_of,
        cutoff_day=cutoff_day(as_of),
        accepted=tuple(record.case_id for record in accepted),
        late=late,
        rejections=rejections,
        baseline_run_id=baseline.digest,
        rerun_run_id=rerun.digest,
        seat_changes=tuple(changes),
        report=rerun.body,
    )
