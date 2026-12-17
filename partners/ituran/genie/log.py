"""Genie conversation log: parse, add keys, mask vehicle IDs."""
import json
import re

import pandas as pd

VEHICLE_ID = re.compile(r"\b[0-9a-f]{24,}\b")
HASH_PREFIX = re.compile(r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{12}\b")


def mask(text: str, prefixes: bool = True) -> str:
    """Mask full vehicle hashes and, by default, 12-char hash prefixes."""
    text = VEHICLE_ID.sub("<VEHICLE_ID>", str(text))
    return HASH_PREFIX.sub("<VEHICLE_ID>", text) if prefixes else text


def _join_parts(raw) -> str:
    """Prompt/response cells are JSON lists of {role, parts:[{type, content}]}."""
    try:
        msgs = json.loads(raw)
    except (TypeError, ValueError):
        return "" if pd.isna(raw) else str(raw)
    return "\n".join(p.get("content", "") for m in msgs for p in m.get("parts", []) if p.get("type") == "text")


def assign_period(t: pd.Series, periods: dict[str, str]) -> pd.Series:
    starts = sorted((pd.Timestamp(v, tz="UTC"), k) for k, v in periods.items())
    out = pd.Series(pd.NA, index=t.index, dtype="object")
    for start, name in starts:
        out[t >= start] = name
    return out


def load(path: str, periods: dict[str, str]) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["time_utc"] = pd.to_datetime(d["time"], utc=True)
    d = d.sort_values("time_utc").reset_index(drop=True)
    d["pid"] = d.index
    d["prompt_text"] = d["prompt"].map(_join_parts)
    d["response_text"] = d["response"].map(_join_parts)
    d["turn"] = d.groupby("conversation_id").cumcount() + 1
    d["period"] = assign_period(d["time_utc"], periods)
    return d[["pid", "time_utc", "conversation_id", "turn", "period", "requester",
              "prompt_text", "response_text", "status_code", "trace_id"]]
