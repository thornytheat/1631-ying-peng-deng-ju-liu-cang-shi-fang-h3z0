"""合成档案：在隔离目录里构造可控的补测场景，供测试使用。"""

import random

from lightbooking.settings import FIELD_BOUNDS, GROUPS


def _measurement(rng, missing=()):
    values = {
        "lead_hr": round(rng.uniform(6, 58), 4),
        "prepay": round(rng.uniform(5, 95), 4),
        "edits": round(rng.uniform(0, 8), 4),
        "late_returns": round(rng.uniform(0, 10), 4),
        "units": round(rng.uniform(2, 9), 4),
        "replacement": round(rng.uniform(3, 8), 4),
        "signed": 0,
    }
    for field in missing:
        values[field] = None
    return values


def build_synthetic_packet(seed=20261128, *, live_missing=4, live_size=5):
    """生成时段隔离的合成档案；现场组（短片棚）前 live_missing 单缺测。

    缺测率设计为 m/n=0.80、补一单 0.60 仍越线、补两单 0.40 才回到门限内，
    从而构造「单笔补测换不了席位、两笔合起来才换」的联合场景。
    """
    rng = random.Random(seed)
    observations = []
    outcomes = []

    def add(case_id, group, day, missing=(), *, signed=0):
        row = {
            "case_id": case_id,
            "group": group,
            "day": day,
            "arrived": day,
            "revision": 1,
            "clock": rng.randrange(0, 96),
            "measurements": _measurement(rng, missing),
        }
        if signed:
            row["measurements"]["signed"] = 1
        observations.append(row)
        outcomes.append(
            {
                "case_id": case_id,
                "available": day + 1,
                "value": rng.choice((0, 1)),
                "occurred": True,
            }
        )

    seq = 0

    def next_id():
        nonlocal seq
        seq += 1
        return f"SYN-{seq:04d}"

    # 训练段 day 1..79，保证每组样本充足（组内 >=14、整体 >=24）。
    for day in range(1, 80):
        group = GROUPS[day % len(GROUPS)]
        add(next_id(), group, day)
    # 校准段 81..108 与回放段 110..132，每段 >=16 单。
    for day in range(81, 133):
        group = GROUPS[(day + 1) % len(GROUPS)]
        add(next_id(), group, day)
    # 待裁决段 133..144：现场组固定为短片棚，共 live_size 单。
    live_ids = []
    live_days = [133 + index // 2 for index in range(live_size)]
    for index in range(live_size):
        missing = ("lead_hr",) if index < live_missing else ()
        case_id = next_id()
        add(case_id, "短片棚", live_days[index], missing)
        live_ids.append(case_id)
    # 其余组也保留现场单，避免 NO_BATCH。
    for offset, group in enumerate(GROUPS[1:], start=1):
        add(next_id(), group, 134 + offset)
    return {"observations": observations, "outcomes": outcomes}, live_ids
