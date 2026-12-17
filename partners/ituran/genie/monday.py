"""Monday activity log (board "Main Ongoing"): one row per column change.

Dates are dd/mm/yyyy. Rows with an empty "who" are mostly automatic field updates.
"""
import pandas as pd

COLS = ["time", "who", "item", "field", "from", "to", "time_diff_min", "month", "group", "created", "type"]


def load(path: str) -> pd.DataFrame:
    d = pd.read_excel(path)
    if len(d.columns) != len(COLS):
        raise ValueError(f"Expected {len(COLS)} columns, got {list(d.columns)}")
    d.columns = COLS
    for c in ("time", "created"):
        d[c] = pd.to_datetime(d[c], format="%d/%m/%Y %H:%M:%S").dt.tz_localize("Asia/Jerusalem")
    d["automatic"] = d.who.isna()
    return d.sort_values("time").reset_index(drop=True)


def status_transitions(m: pd.DataFrame) -> pd.DataFrame:
    """Status changes per item with the time spent in the previous status."""
    s = m[m.field.eq("Status")].sort_values(["item", "time"]).copy()
    s["prev_time"] = s.groupby("item").time.shift()
    s["hours_in_prev"] = (s.time - s.prev_time).dt.total_seconds() / 3600
    return s[["item", "time", "who", "from", "to", "group", "hours_in_prev"]]


def items(m: pd.DataFrame) -> list[str]:
    return sorted(m["item"].dropna().unique().tolist())


def coverage(m: pd.DataFrame) -> dict:
    return {"rows": len(m), "items": m.item.nunique(),
            "from": str(m.time.min()), "to": str(m.time.max()),
            "status_changes": int(m.field.eq("Status").sum()),
            "automatic_share": round(float(m.automatic.mean()), 3)}
