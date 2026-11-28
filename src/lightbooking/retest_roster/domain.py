"""补测名单的试探空间与取灯时点规则。"""

from itertools import product

from ..settings import FIELD_BOUNDS


def cutoff_day(as_of: int) -> int:
    """取灯时点：快照日上午裁决，只有当日及之前能完成的补测可入选。"""
    return as_of


def can_finish_before_pickup(record, as_of: int) -> bool:
    # 入账日已过取灯时点的单据，补测结果赶不上本次分派。
    return record.arrived <= cutoff_day(as_of)


def probe_points(field: str) -> tuple[float, ...]:
    low, high = FIELD_BOUNDS[field]
    if (low, high) == (0, 1):
        # 合同标志只接受 0/1。
        return (0.0, 1.0)
    return (float(low), (low + high) / 2, float(high))


def build_probes(missing: tuple[str, ...]) -> list:
    from .contracts import Probe

    options = [(field, probe_points(field)) for field in missing]
    probes = []
    for values in product(*(points for _, points in options)):
        chosen = dict(zip((field for field, _ in options), values))
        label = "|".join(
            f"{field}={chosen[field]:g}" for field, _ in options
        )
        probes.append(Probe(chosen, label))
    return probes


def joint_probes(cases: dict[str, tuple[str, ...]]) -> list:
    """组合单只取每组缺项的下界与上界，控制试探次数。"""
    from .contracts import Probe

    axes = []
    for case_id, missing in cases.items():
        for field in missing:
            low, high = FIELD_BOUNDS[field]
            axes.append((case_id, field, (float(low), float(high))))
    probes = []
    for values in product(*(points for _, _, points in axes)):
        probes.append(
            Probe(
                {
                    case_id: {field: value}
                    for (case_id, field, _), value in zip(axes, values)
                },
                "|".join(
                    f"{case_id}.{field}={value:g}"
                    for (case_id, field, _), value in zip(axes, values)
                ),
            )
        )
    return probes


def is_late(record, arrived: int, as_of: int) -> bool:
    """补测记录过了取灯时点即为晚到，按补测前数据分派。"""
    return arrived > cutoff_day(as_of) or arrived < record.day


def within_allowed_range(field: str, value: float) -> bool:
    low, high = FIELD_BOUNDS[field]
    return low <= value <= high and not (
        (low, high) == (0, 1) and value not in (0.0, 1.0)
    )


def patched_packet(packet: dict, patches: dict[str, dict[str, float]]) -> dict:
    """复制档案并把指定单据的缺项替换为补测值；训练/回放冻结逻辑不变。"""
    observations = []
    for row in packet["observations"]:
        case_id = row.get("case_id")
        if case_id in patches and isinstance(row.get("measurements"), dict):
            updated = dict(row)
            measurements = dict(row["measurements"])
            for field, value in patches[case_id].items():
                measurements[field] = value
            updated["measurements"] = measurements
            observations.append(updated)
        else:
            observations.append(row)
    return {"observations": observations, "outcomes": list(packet["outcomes"])}
