from copy import deepcopy
from dataclasses import asdict

import pytest

from lightbooking.engine import ROOT, plan
from lightbooking.lighting_holds.service import sample
from lightbooking.retest_roster.contracts import JointImpact
from lightbooking.retest_roster.domain import (
    build_probes,
    can_finish_before_pickup,
    cutoff_day,
    is_late,
    patched_packet,
    within_allowed_range,
)
from lightbooking.retest_roster.service import (
    DEFAULT_SLOT_BUDGET,
    MAX_JOINT_AXES,
    apply_retests,
    build_roster,
)
from lightbooking.settings import DEFAULT_BUDGET, DEFAULT_DAY

from retest_builders import build_synthetic_packet


@pytest.fixture(scope="module")
def synthetic():
    packet, live = build_synthetic_packet()
    return packet, live


def _nullify(packet, case_id, field):
    for row in packet["observations"]:
        if row.get("case_id") == case_id:
            row["measurements"][field] = None
            return
    raise KeyError(case_id)


# ---------------------------------------------------------------- 试探空间


def test_probes_cover_allowed_range_including_binary_signed():
    lead = build_probes(("lead_hr",))
    assert [probe.values["lead_hr"] for probe in lead] == [2.0, 32.0, 62.0]
    signed = build_probes(("signed",))
    assert {probe.values["signed"] for probe in signed} == {0.0, 1.0}
    combo = build_probes(("lead_hr", "signed"))
    assert len(combo) == 6
    assert all(set(probe.values) == {"lead_hr", "signed"} for probe in combo)


def test_within_allowed_range_enforces_device_bounds_and_binary():
    assert within_allowed_range("lead_hr", 2.0) and within_allowed_range("lead_hr", 62.0)
    assert not within_allowed_range("lead_hr", 1.9)
    assert within_allowed_range("signed", 0.0) and within_allowed_range("signed", 1.0)
    assert not within_allowed_range("signed", 0.5)


def test_patched_packet_only_changes_targeted_missing_fields(synthetic):
    packet, live = synthetic
    case_id = live[0]
    original = next(
        row for row in packet["observations"] if row.get("case_id") == case_id
    )
    assert original["measurements"]["lead_hr"] is None
    patched = patched_packet(packet, {case_id: {"lead_hr": 11.0}})
    changed = next(
        row for row in patched["observations"] if row.get("case_id") == case_id
    )
    assert changed["measurements"]["lead_hr"] == 11.0
    # 原档案不被修改，其余字段保持一致。
    assert original["measurements"]["lead_hr"] is None
    untouched = [
        row for row in patched["observations"] if row.get("case_id") != case_id
    ]
    assert all(isinstance(row.get("measurements"), dict) for row in untouched)


# ------------------------------------------------ 规则 1+2：席位决定名额，而非估分波动


def test_roster_uses_seat_flip_not_score_swing(packet, report):
    # 种子档案候选窗里 LIGHT-136-02 缺 lead_hr，怎么填都不换席位。
    roster = build_roster(
        packet,
        as_of=DEFAULT_DAY,
        capacity=DEFAULT_BUDGET,
        slot_budget=DEFAULT_SLOT_BUDGET,
    )
    impact = next(item for item in roster.impacts if item.case_id == "LIGHT-136-02")
    assert impact.max_score_delta > 0  # 估分确有波动
    assert impact.changes_seat is False
    assert "LIGHT-136-02" in roster.inert_cases
    assert all(entry.case_id != "LIGHT-136-02" for entry in roster.entries)


def test_single_seat_flip_enters_roster_and_consumes_one_slot(packet):
    # 把取灯边界附近的单改成缺测，制造可换席位的单笔补测。
    _nullify(packet, "LIGHT-144-02", "lead_hr")
    roster = build_roster(packet, as_of=DEFAULT_DAY, capacity=3, slot_budget=4)
    entry = next(item for item in roster.entries if item.case_id == "LIGHT-144-02")
    assert entry.basis == "SINGLE_FLIP" and entry.slots == 1
    assert entry.flips  # 记录具体换了哪些席位
    assert roster.slots_used <= 4


def test_slot_budget_is_hard_cap_and_zero_returns_empty(packet):
    _nullify(packet, "LIGHT-144-02", "lead_hr")
    empty = build_roster(packet, as_of=DEFAULT_DAY, capacity=3, slot_budget=0)
    assert empty.entries == () and empty.slots_used == 0
    capped = build_roster(packet, as_of=DEFAULT_DAY, capacity=3, slot_budget=1)
    assert capped.slots_used == 1


def test_invalid_slot_budget_rejected(packet):
    with pytest.raises(ValueError, match="补测名额"):
        build_roster(packet, as_of=DEFAULT_DAY, capacity=3, slot_budget=1.5)
    with pytest.raises(ValueError, match="补测名额"):
        build_roster(packet, as_of=DEFAULT_DAY, capacity=3, slot_budget=101)


# ---------------------------------------------- 规则 3：缺项怎么填都不影响分派


def test_inert_cases_never_occupy_slots_even_with_large_budget(packet):
    roster = build_roster(
        packet, as_of=DEFAULT_DAY, capacity=DEFAULT_BUDGET, slot_budget=100
    )
    chosen = {entry.case_id for entry in roster.entries}
    assert not chosen.intersection(roster.inert_cases)
    for case_id in roster.inert_cases:
        impact = next(item for item in roster.impacts if item.case_id == case_id)
        assert impact.changes_seat is False and impact.sealed_lock is False


# ------------------------------------------ 规则 4：两笔单独不行、合起来换席位


def test_joint_group_needed_when_neither_alone_flips(synthetic):
    packet, live = synthetic
    roster = build_roster(
        packet, as_of=DEFAULT_DAY, capacity=DEFAULT_BUDGET, slot_budget=8
    )
    missing = set(live[:4])
    # 四笔缺测单单独补测都换不了席位。
    assert all(
        not item.changes_seat
        for item in roster.impacts
        if item.case_id in missing
    )
    # 但存在两两组合可以换席位，且组合进入名单。
    assert roster.joint_groups
    assert all(isinstance(group, JointImpact) and group.changes_seat for group in roster.joint_groups)
    joint_members = {entry.case_id for entry in roster.entries if entry.basis == "JOINT_FLIP"}
    assert joint_members <= missing and joint_members
    # 联合名单的席位变动确实由两笔补测共同触发。
    for group in roster.joint_groups:
        assert len(group.members) == 2 and group.flips


def test_joint_group_skips_overlarge_axis_space_without_exploding(synthetic):
    packet, live = synthetic
    # 五笔缺测单两两组合仍受 MAX_JOINT_AXES=4 约束；轴数超限的组合被跳过。
    roster = build_roster(
        packet, as_of=DEFAULT_DAY, capacity=DEFAULT_BUDGET, slot_budget=8
    )
    assert MAX_JOINT_AXES == 4
    # 每个入选组合最多 4 个试探轴（两笔各一个缺项 => 2 轴）。
    for group in roster.joint_groups:
        assert len(group.members) == 2
        assert group.probe_label != "AXES_TOO_MANY"


def test_joint_entries_respect_budget_and_do_not_double_book(synthetic):
    packet, _ = synthetic
    roster = build_roster(
        packet, as_of=DEFAULT_DAY, capacity=DEFAULT_BUDGET, slot_budget=2
    )
    ids = [entry.case_id for entry in roster.entries]
    assert len(ids) == len(set(ids))
    assert roster.slots_used <= 2


# ------------------------------------------------ 规则 5：晚到补测按补测前分派


def test_late_retest_after_pickup_keeps_baseline_and_is_quarantined(synthetic):
    packet, live = synthetic
    case_id = live[0]
    result = apply_retests(
        packet,
        [{"case_id": case_id, "arrived": DEFAULT_DAY + 1, "readings": {"lead_hr": 9.0}}],
        as_of=DEFAULT_DAY,
        capacity=DEFAULT_BUDGET,
    )
    assert result.rerun_run_id is None
    assert result.accepted == ()
    assert [record.case_id for record in result.late] == [case_id]
    assert any(item.code == "AFTER_PICKUP" for item in result.rejections)
    assert result.cutoff_day == cutoff_day(DEFAULT_DAY)


def test_is_late_uses_pickup_cutoff_and_occurrence_day(synthetic):
    packet, live = synthetic
    from lightbooking.lighting_holds.book import observation as parse_observation

    record = parse_observation(
        next(row for row in packet["observations"] if row.get("case_id") == live[0])
    )
    assert is_late(record, DEFAULT_DAY, DEFAULT_DAY) is False
    assert is_late(record, DEFAULT_DAY + 1, DEFAULT_DAY) is True
    assert is_late(record, record.day - 1, DEFAULT_DAY) is True


def test_pickup_cutoff_matches_snapshot_and_gates_finishability(synthetic):
    packet, live = synthetic
    from lightbooking.lighting_holds.book import observation as parse_observation

    record = parse_observation(
        next(row for row in packet["observations"] if row.get("case_id") == live[0])
    )
    assert cutoff_day(DEFAULT_DAY) == DEFAULT_DAY
    # 入账不晚于取灯时点才赶得上当班补测。
    assert can_finish_before_pickup(record, DEFAULT_DAY) is True
    late_record = parse_observation(
        {**next(row for row in packet["observations"] if row.get("case_id") == live[0]),
         "arrived": DEFAULT_DAY + 1}
    )
    assert can_finish_before_pickup(late_record, DEFAULT_DAY) is False


# -------------------------------------- 规则 6：及时补测重算估分和席位，不泄漏


def test_timely_retests_recompute_estimates_and_seats(synthetic):
    packet, live = synthetic
    before = plan(packet, as_of=DEFAULT_DAY, capacity=DEFAULT_BUDGET)
    result = apply_retests(
        packet,
        [
            {"case_id": live[0], "arrived": DEFAULT_DAY, "readings": {"lead_hr": 8.0}},
            {"case_id": live[1], "arrived": DEFAULT_DAY, "readings": {"lead_hr": 26.0}},
        ],
        as_of=DEFAULT_DAY,
        capacity=DEFAULT_BUDGET,
    )
    assert result.rerun_run_id and result.rerun_run_id != result.baseline_run_id
    assert set(result.accepted) == {live[0], live[1]}
    # 席位确实发生重算，且给出逐单前后状态。
    changed = {item["case_id"] for item in result.seat_changes}
    assert changed
    baseline_status = {row["case_id"]: row["status"] for row in before.body["decisions"]}
    for item in result.seat_changes:
        assert item["before"] == baseline_status[item["case_id"]]


def test_retest_does_not_leak_live_sample_into_fitted_model(synthetic):
    packet, live = synthetic
    baseline = plan(packet, as_of=DEFAULT_DAY, capacity=DEFAULT_BUDGET)
    result = apply_retests(
        packet,
        [{"case_id": live[0], "arrived": DEFAULT_DAY, "readings": {"lead_hr": 8.0}}],
        as_of=DEFAULT_DAY,
        capacity=DEFAULT_BUDGET,
    )
    fitted_keys = (
        "algorithm",
        "training_support",
        "incumbent",
        "cohort_priors",
        "warnings",
        "parameters",
    )
    # 训练冻结日不变，拟合参数与回放证据完全一致；变化的只可能是现场汇总。
    for key in fitted_keys:
        assert result.report["model"][key] == baseline.body["model"][key]
    assert result.report["evaluation"] == baseline.body["evaluation"]


def test_retest_rejects_out_of_range_unknown_and_already_measured(synthetic):
    packet, live = synthetic
    result = apply_retests(
        packet,
        [
            {"case_id": live[0], "arrived": DEFAULT_DAY, "readings": {"lead_hr": 999.0}},
            {"case_id": "GHOST-1", "arrived": DEFAULT_DAY, "readings": {"lead_hr": 5.0}},
            {"case_id": live[4], "arrived": DEFAULT_DAY, "readings": {"lead_hr": 5.0}},
            {"case_id": live[0], "arrived": DEFAULT_DAY, "readings": {"mystery": 1.0}},
        ],
        as_of=DEFAULT_DAY,
        capacity=DEFAULT_BUDGET,
    )
    codes = {item.code for item in result.rejections}
    assert codes == {"INVALID", "UNKNOWN_CASE"}
    assert result.rerun_run_id is None


def test_duplicate_and_conflicting_retests_are_audited_without_double_apply(synthetic):
    packet, live = synthetic
    case_id = live[0]
    result = apply_retests(
        packet,
        [
            {"case_id": case_id, "arrived": DEFAULT_DAY, "readings": {"lead_hr": 8.0}},
            {"case_id": case_id, "arrived": DEFAULT_DAY, "readings": {"lead_hr": 8.0}},
            {"case_id": case_id, "arrived": DEFAULT_DAY, "readings": {"lead_hr": 30.0}},
        ],
        as_of=DEFAULT_DAY,
        capacity=DEFAULT_BUDGET,
    )
    # 首份有效回执生效，重送审计、异值隔离，只回填一次。
    assert result.accepted == (case_id,)
    codes = {item.code for item in result.rejections}
    assert codes == {"EXACT_REPLAY", "REVISION_CONFLICT"}
    applied = result.report["row_evidence"][case_id]["measurements"]["lead_hr"]
    assert applied == 8.0


def test_retest_before_occurrence_day_is_invalid_not_late(synthetic):
    packet, live = synthetic
    case_id = live[0]
    from lightbooking.lighting_holds.book import observation as parse_observation

    day = parse_observation(
        next(row for row in packet["observations"] if row.get("case_id") == case_id)
    ).day
    result = apply_retests(
        packet,
        [{"case_id": case_id, "arrived": day - 1, "readings": {"lead_hr": 8.0}}],
        as_of=DEFAULT_DAY,
        capacity=DEFAULT_BUDGET,
    )
    assert result.late == () and result.rerun_run_id is None
    assert [item.code for item in result.rejections] == ["INVALID"]


# ------------------------------------------------------- 规则 7：业务锁照旧


def test_held_cases_are_flagged_and_never_consume_retest_slots(packet):
    # 制造一笔合同已签 + 缺测的单：合同锁优先，补测非锁定字段也解不开锁。
    # units/replacement/signed 必须齐全才会落 BUSINESS_LOCK，因此缺测选非关键的 prepay。
    target = None
    for row in packet["observations"]:
        if (
            isinstance(row.get("measurements"), dict)
            and row["measurements"].get("signed") == 1
            and DEFAULT_DAY - 11 <= row["day"] <= DEFAULT_DAY
        ):
            target = row["case_id"]
            row["measurements"]["prepay"] = None
            break
    assert target is not None
    roster = build_roster(
        packet, as_of=DEFAULT_DAY, capacity=DEFAULT_BUDGET, slot_budget=8
    )
    impact = next(item for item in roster.impacts if item.case_id == target)
    assert impact.sealed_lock is True
    assert all(entry.case_id != target for entry in roster.entries)
    # 合同锁状态在所有试探下保持 held。
    baseline = plan(packet, as_of=DEFAULT_DAY, capacity=DEFAULT_BUDGET)
    locked = next(
        row for row in baseline.body["decisions"] if row["case_id"] == target
    )
    assert locked["status"] == "held" and locked["reason"] == "BUSINESS_LOCK"


def test_roster_is_deterministic_across_calls(synthetic):
    packet, _ = synthetic
    first = asdict(
        build_roster(packet, as_of=DEFAULT_DAY, capacity=DEFAULT_BUDGET, slot_budget=8)
    )
    second = asdict(
        build_roster(deepcopy(packet), as_of=DEFAULT_DAY, capacity=DEFAULT_BUDGET, slot_budget=8)
    )
    assert first == second


def test_roster_serializes_without_nan_and_reports_cutoff(synthetic):
    import json

    packet, _ = synthetic
    roster = build_roster(
        packet, as_of=DEFAULT_DAY, capacity=DEFAULT_BUDGET, slot_budget=8
    )
    payload = json.dumps(asdict(roster), ensure_ascii=False, allow_nan=False)
    parsed = json.loads(payload)
    assert parsed["cutoff_day"] == DEFAULT_DAY
    assert parsed["capacity"] == DEFAULT_BUDGET
