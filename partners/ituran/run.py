"""Pipeline entry point. Usage:
    python -m partners.ituran.run parse          # Genie log -> out/genie.parquet
    python -m partners.ituran.run themes         # + ML themes
    python -m partners.ituran.run export-llm     # masked batches for the LLM labeler
    python -m partners.ituran.run merge-llm      # + LLM labels, + novelty refinement
    python -m partners.ituran.run monday         # Monday coverage + status transitions
"""
import json
import sys
from pathlib import Path

import pandas as pd

from .genie import config, llm_labels, log, monday, novelty, themes


def main(step: str, cfg_path: str | None = None) -> None:
    cfg = config.load(cfg_path)
    P = cfg["paths"]
    out = Path(P["out_dir"])
    if step == "parse":
        g = log.load(P["genie_log"], cfg["periods"])
        g.to_pickle(out / "genie.pkl")
        print(len(g), "prompts,", g.conversation_id.nunique(), "conversations")
    elif step == "themes":
        g, info = themes.cluster(pd.read_pickle(out / "genie.pkl"))
        g.to_pickle(out / "genie_themes.pkl")
        print(info)
        print(json.dumps(themes.top_terms(g), ensure_ascii=False, indent=1))
    elif step == "export-llm":
        g = pd.read_pickle(out / "genie_themes.pkl")
        items = monday.items(monday.load(P["monday_log"]))
        for p in llm_labels.export_batches(g, items, Path(P["llm_labels"])):
            print(p)
    elif step == "merge-llm":
        g = llm_labels.merge(pd.read_pickle(out / "genie_themes.pkl"), Path(P["llm_labels"]))
        g = novelty.refine(g)
        g.drop(columns=["prompt_text", "response_text"]).to_csv(out / "genie_prompts_labeled.csv", index=False)
        print(pd.crosstab(g.novelty, g.period))
    elif step == "monday":
        m = monday.load(P["monday_log"])
        print(monday.coverage(m))
        monday.status_transitions(m).to_csv(out / "monday_status_transitions.csv", index=False)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:2] or ["?"])
