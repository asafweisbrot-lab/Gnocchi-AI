"""LLM labeling: export masked batches, merge returned labels.

The labeler (Claude subagents or LiteLLM via GNOCCHI_JUDGE_MODEL) gets one batch file and
returns one JSON list of objects per batch, following SPEC.
"""
import json
from pathlib import Path

import pandas as pd

from .log import mask

SPEC = {
    "action": ["build_or_change_code", "investigate_why", "explore_new_question", "inventory_readonly",
               "learn_or_setup", "lookup", "correct_genie", "test_or_reask", "other"],
    "object": ["own_agent", "business_data_analysis", "data_pipeline_tables", "platform", "other"],
    "new_vs_iteration": ["new", "iteration"],
    "friction": "bool: the prompt exists because the previous answer failed, was wrong, misunderstood or empty",
    "answer_status": ["done_verified", "done_unverified", "blocked", "explanation_only", "empty"],
    "manual_minutes": "int: minutes for an experienced data engineer without AI",
    "genie_minutes": "int",
    "monday_item": "exact Monday item name or null (strict)",
    "note": "<=12 words",
}


def export_batches(g: pd.DataFrame, monday_items: list[str], out: Path, n_batches: int = 4,
                   context_turns: int = 3, answer_chars: int = 1500) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, r in g.iterrows():
        prev = g[(g.conversation_id == r.conversation_id) & (g.turn < r.turn)].tail(context_turns)
        rows.append({
            "pid": int(r.pid), "turn": int(r.turn),
            "earlier_turns": [mask(p)[:400] for p in prev.prompt_text],
            "prompt": mask(r.prompt_text),
            "answer": mask(r.response_text)[:answer_chars],
        })
    (out / "monday_items.json").write_text(json.dumps(monday_items, ensure_ascii=False, indent=1))
    (out / "spec.json").write_text(json.dumps(SPEC, indent=1))
    paths = []
    for i in range(n_batches):
        p = out / f"batch_{i}.json"
        p.write_text(json.dumps(rows[i::n_batches], ensure_ascii=False, indent=1))
        paths.append(p)
    return paths


def merge(g: pd.DataFrame, label_dir: Path) -> pd.DataFrame:
    labels = pd.concat([pd.DataFrame(json.loads(p.read_text())) for p in sorted(Path(label_dir).glob("labels_*.json"))])
    bad = {c: sorted(set(labels[c].dropna()) - set(v)) for c, v in SPEC.items()
           if isinstance(v, list) and c in labels}
    bad = {c: v for c, v in bad.items() if v}
    if bad:
        raise ValueError(f"Labels outside the spec: {bad}")
    missing = set(g.pid) - set(labels.pid)
    if missing:
        raise ValueError(f"{len(missing)} prompts have no label, e.g. {sorted(missing)[:5]}")
    labels = labels.drop_duplicates("pid").add_prefix("llm_").rename(columns={"llm_pid": "pid"})
    return g.merge(labels, on="pid", how="left")
