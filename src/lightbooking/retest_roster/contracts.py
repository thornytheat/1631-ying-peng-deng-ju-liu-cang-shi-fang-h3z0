from dataclasses import dataclass


@dataclass(frozen=True)
class RetestRecord:
    """一笔补测回执：在 arrived 当日把测量字段更新为 readings。"""

    case_id: str
    arrived: int
    readings: dict[str, float]


@dataclass(frozen=True)
class RetestRejection:
    code: str
    case_id: str
    detail: str
    occurrences: int = 1


@dataclass(frozen=True)
class Probe:
    """一组试探补测值，覆盖一个或多个缺项字段。"""

    values: dict[str, float]
    label: str


@dataclass(frozen=True)
class RetestImpact:
    case_id: str
    missing: tuple[str, ...]
    probes: int
    changes_seat: bool
    flips: tuple[str, ...]
    min_score_delta: float
    max_score_delta: float
    sealed_lock: bool


@dataclass(frozen=True)
class JointImpact:
    members: tuple[str, ...]
    changes_seat: bool
    flips: tuple[str, ...]
    probe_label: str


@dataclass(frozen=True)
class RosterEntry:
    case_id: str
    missing: tuple[str, ...]
    basis: str
    flips: tuple[str, ...]
    score_swing: float
    slots: int


@dataclass(frozen=True)
class RetestRoster:
    as_of: int
    cutoff_day: int
    capacity: int
    slot_budget: int
    slots_used: int
    entries: tuple[RosterEntry, ...]
    joint_groups: tuple[JointImpact, ...]
    impacts: tuple[RetestImpact, ...]
    inert_cases: tuple[str, ...]
    not_testable: tuple[str, ...]
    rejections: tuple[RetestRejection, ...]


@dataclass(frozen=True)
class RetestApplication:
    """补测回执按时点裁决后的重算结果。"""

    as_of: int
    cutoff_day: int
    accepted: tuple[str, ...]
    late: tuple[RetestRecord, ...]
    rejections: tuple[RetestRejection, ...]
    baseline_run_id: str
    rerun_run_id: str | None
    seat_changes: tuple[dict, ...]
    report: dict | None
