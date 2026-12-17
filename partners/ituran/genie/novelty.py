"""Refine the LLM's new-vs-iteration label with a "familiar topic" test.

A prompt's topic is familiar if its ML theme already appeared in an EARLIER conversation
(one that started before this prompt's conversation). Three levels:
  iteration                 LLM says the prompt continues earlier work
  new_question_known_topic  LLM says new, but the theme was already seen
  new_topic                 LLM says new, and the theme was not seen before
"""
import pandas as pd


def refine(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    start = g.groupby("conversation_id").time_utc.transform("min")
    conv = g.assign(start=start).groupby("conversation_id").agg(
        start=("start", "first"), theme=("ml_theme_cluster", "first"))
    first_seen = conv.groupby("theme").start.min()
    g["theme_seen_before"] = start > g.ml_theme_cluster.map(first_seen)
    is_new = g.llm_new_vs_iteration.eq("new")
    g["novelty"] = "iteration"
    g.loc[is_new & g.theme_seen_before, "novelty"] = "new_question_known_topic"
    g.loc[is_new & ~g.theme_seen_before, "novelty"] = "new_topic"
    return g
