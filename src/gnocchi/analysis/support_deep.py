"""Support scenario for the demo: a hospitality platform for small property owners (hosts).

Everything is synthetic. 200 human support agents work in six teams across three shifts; an AI
first-line agent answers hosts first and either resolves the ticket or hands it to a person.
It went live team by team during 2025; Payments & Billing never got it. Effects are planted
per ticket type and shift, so every estimate can be checked against the truth.

Outputs data/demo/support.json for the demo's Support tab and the questions Gnocchi raises
from the targets' actual attainment.

    PYTHONPATH=src python -m gnocchi.analysis.support_deep
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from gnocchi.analysis.demo import ols
from gnocchi.synth.common import ROOT

OUT = ROOT / "data" / "demo" / "support.json"

TEAMS = {  # headcount, launch month of the AI agent (None = never), resolution speed factor
    "EMEA English support": (45, 3, 0.9), "EMEA Southern support": (35, 5, 1.0), "Americas support": (50, 6, 1.0),
    "APAC support": (30, 9, 1.35), "Onboarding support": (15, 4, 0.85), "Payments & Billing support": (25, None, 1.1)}
SHIFTS = {"Day": (0.55, 1.0, 1.0), "Evening": (0.30, 1.2, 1.05), "Night & weekend": (0.15, 1.9, 1.15)}  # share, resolution x, touch x
TYPES = {  # mix, human min, resolution h, base FCR, base CSAT, escalation, AI resolve share, handoff minutes x, CSAT shift when AI first
    "Booking changes":        (0.22, 14, 10, 0.62, 4.45, 0.06, 0.55, 0.85, +0.04),
    "Calendar & channel sync": (0.15, 22, 20, 0.48, 4.30, 0.12, 0.35, 0.85, +0.02),
    "Listing setup":          (0.12, 18, 14, 0.58, 4.50, 0.05, 0.50, 0.85, +0.03),
    "Account & login":        (0.10, 9, 6, 0.75, 4.40, 0.03, 0.70, 0.90, +0.05),
    "Payouts & payments":     (0.18, 26, 30, 0.45, 4.10, 0.14, 0.12, 1.08, -0.06),
    "Guest disputes & damage": (0.13, 38, 48, 0.30, 3.90, 0.22, 0.04, 1.00, -0.12),
    "Pricing & fees":         (0.10, 16, 12, 0.60, 4.35, 0.07, 0.40, 0.88, +0.01)}
TEAM_MIX = {"Payments & Billing support": {"Payouts & payments": 0.6, "Pricing & fees": 0.3, "Booking changes": 0.1},
            "Onboarding support": {"Listing setup": 0.5, "Account & login": 0.2, "Calendar & channel sync": 0.2, "Booking changes": 0.1}}
TARGETS = [
    {"id": "ttr", "kr": "Cut median time to resolution under 12 hours", "metric": "Median time to resolution", "unit": "h", "goal": 12.0, "better": "low"},
    {"id": "fcr", "kr": "Raise first-contact resolution to 70%", "metric": "First-contact resolution", "unit": "%", "goal": 70.0, "better": "high"},
    {"id": "min", "kr": "Cut human handling time 25% from Q1", "metric": "Human minutes per ticket vs Q1", "unit": "%", "goal": -25.0, "better": "low"},
    {"id": "csat", "kr": "Keep host CSAT at 4.5 or higher", "metric": "Host CSAT", "unit": "", "goal": 4.5, "better": "high"},
    {"id": "esc", "kr": "Keep escalations to tier 2 under 10%", "metric": "Escalated to tier 2", "unit": "%", "goal": 10.0, "better": "low"}]
FTE_HOURS = 1650 * 0.7   # handling hours per agent-year (70% of paid hours on tickets)
W = 12                   # each simulated ticket stands for 12 real ones (about 720K a year)
TOL = {"ttr": 0.05, "fcr": 1.0, "min": 2.0, "csat": 0.03, "esc": 0.5}


def simulate(rng, n=60000) -> pd.DataFrame:
    tn = list(TEAMS); hc = np.array([TEAMS[t][0] for t in tn], float)
    team = rng.choice(tn, n, p=hc / hc.sum())
    sh = list(SHIFTS); shift = rng.choice(sh, n, p=[SHIFTS[s][0] for s in sh])
    month = rng.integers(1, 13, n)
    ty = list(TYPES); base_p = np.array([TYPES[t][0] for t in ty])
    ttype = np.empty(n, dtype=object)
    for t in tn:
        m = team == t
        mix = TEAM_MIX.get(t)
        p = np.array([mix.get(k, 0.0) for k in ty]) if mix else base_p
        ttype[m] = rng.choice(ty, m.sum(), p=p / p.sum())
    df = pd.DataFrame({"team": team, "shift": shift, "month": month, "type": ttype})
    T = df.type.map(TYPES); S = df["shift"].map(SHIFTS)
    g = lambda i: T.map(lambda v: v[i]).to_numpy(float)
    start = df.team.map(lambda t: TEAMS[t][1] or 99).to_numpy()
    live = df.month.to_numpy() >= start
    ramp = np.clip((df.month.to_numpy() - start + 1) / 3, 0, 1)
    touch = live & (rng.random(n) < 0.88 * ramp * S.map(lambda v: v[2]).to_numpy())
    resolve = touch & (rng.random(n) < np.clip(g(6) * S.map(lambda v: v[2]).to_numpy(), 0, 0.95))
    speed = df.team.map(lambda t: TEAMS[t][2]).to_numpy() * S.map(lambda v: v[1]).to_numpy()
    minutes = g(1) * np.exp(rng.normal(0, 0.35, n))
    res_h = g(2) * speed * np.exp(rng.normal(0, 0.6, n))
    fcr = rng.random(n) < g(3)
    csat = np.clip(g(4) + rng.normal(0, 0.55, n), 1, 5)
    esc = rng.random(n) < g(5)
    handoff = touch & ~resolve
    minutes = np.where(resolve, 0.0, np.where(handoff, minutes * g(7), minutes))
    res_h = np.where(resolve, np.exp(rng.normal(np.log(0.6), 0.5, n)), np.where(handoff, res_h * 0.9, res_h))
    fcr = np.where(resolve, True, fcr)
    esc = np.where(handoff & (g(7) > 1), rng.random(n) < g(5) * 1.25, np.where(resolve, False, esc))
    csat = np.clip(np.where(touch, csat + g(8), csat), 1, 5)
    df["ai_live"] = live.astype(int); df["ai_touched"] = touch.astype(int); df["ai_resolved"] = resolve.astype(int)
    df["human_min"] = minutes; df["res_h"] = res_h; df["log_res"] = np.log(res_h)
    df["fcr"] = fcr.astype(float); df["csat"] = csat; df["esc"] = esc.astype(float)
    return df


FE = ["team", "month", "type", "shift"]


def effect(df, y, groups=None, col=None, reps=40, seed=3):
    """Staggered-rollout estimate of the agent being live (intent to treat), optionally one per group."""
    def fit(d):
        d = d.copy(); xs = []
        if groups:
            for gname in groups:
                c = f"ai__{gname}"; d[c] = d.ai_live * (d[col] == gname); xs.append(c)
        else:
            xs = ["ai_live"]
        r = ols(d, y, xs, FE)
        return [r[x][0] for x in xs]
    est = fit(df)
    g = np.random.default_rng(seed); bs = []
    for _ in range(reps):
        bs.append(fit(df.iloc[g.integers(0, len(df), len(df))]))
    bs = np.array(bs)
    lo, hi = np.percentile(bs, 5, axis=0), np.percentile(bs, 95, axis=0)
    keys = groups or ["all"]
    return {k: (float(est[i]), float(lo[i]), float(hi[i])) for i, k in enumerate(keys)}


def metric(d, tid, q1=None):
    if tid == "ttr": return float(d.res_h.median())
    if tid == "fcr": return float(d.fcr.mean() * 100)
    if tid == "csat": return float(d.csat.mean())
    if tid == "esc": return float(d.esc.mean() * 100)
    if tid == "min": return float((d.human_min.mean() / q1 - 1) * 100)


def hit(t, v):
    return v <= t["goal"] if t["better"] == "low" else v >= t["goal"]


def main() -> None:
    rng = np.random.default_rng(29)
    df = simulate(rng)
    teams = list(TEAMS); treated = [t for t in teams if TEAMS[t][1]]
    # ---- department effects
    dept = {}
    for y, lab in [("human_min", "Human minutes per ticket"), ("log_res", "Time to resolution"), ("fcr", "First-contact resolution"),
                   ("csat", "Host CSAT"), ("esc", "Escalated to tier 2")]:
        e = effect(df, y)["all"]; dept[y] = {"label": lab, "est": e[0], "lo": e[1], "hi": e[2]}
    base_min = df[df.ai_live == 0].human_min.mean()
    by_team = effect(df, "human_min", treated, "team")
    by_shift = effect(df, "human_min", list(SHIFTS), "shift")
    by_type = effect(df, "human_min", list(TYPES), "type")
    by_type_csat = effect(df, "csat", list(TYPES), "type", reps=30)
    by_team_res = effect(df, "log_res", treated, "team", reps=30)
    by_team_fcr = effect(df, "fcr", treated, "team", reps=30)
    by_team_csat = effect(df, "csat", treated, "team", reps=30)
    by_team_esc = effect(df, "esc", treated, "team", reps=30)
    # truth for the check
    truth_min = float((df[df.ai_live == 1].human_min.mean()))
    live = df[df.ai_live == 1]
    saved_min = -dept["human_min"]["est"] * len(live) * W
    q4 = df[df.month >= 10]; q4_live = q4[q4.ai_live == 1]
    fte_run = -dept["human_min"]["est"] * len(q4_live) * W * 4 / 60 / FTE_HOURS
    fte_year = saved_min / 60 / FTE_HOURS
    # ---- attainment, per team and department, with and without the agent (Q4)
    q1 = df[df.month <= 3]
    att = []
    for scope in teams + ["Department"]:
        d = q4 if scope == "Department" else q4[q4.team == scope]
        b = q1 if scope == "Department" else q1[q1.team == scope]
        b_min = (b[b.ai_live == 0].human_min.mean() if (b.ai_live == 0).any() else b.human_min.mean())
        share = float(d.ai_live.mean())
        row = {"scope": scope, "live_share": round(share, 2), "cells": {}}
        for t in TARGETS:
            v = metric(d, t["id"], b_min)
            ef = None
            if share > 0:
                if scope == "Department":
                    pick = {"ttr": dept["log_res"]["est"], "fcr": dept["fcr"]["est"], "csat": dept["csat"]["est"], "esc": dept["esc"]["est"], "min": dept["human_min"]["est"]}[t["id"]]
                else:
                    pick = {"ttr": by_team_res[scope][0], "fcr": by_team_fcr[scope][0], "csat": by_team_csat[scope][0], "esc": by_team_esc[scope][0], "min": by_team[scope][0]}[t["id"]]
                if t["id"] == "ttr": wo = v / np.exp(pick * share)
                elif t["id"] in ("fcr", "esc"): wo = v - pick * 100 * share
                elif t["id"] == "csat": wo = v - pick * share
                else: wo = ((d.human_min.mean() - pick * share) / b_min - 1) * 100
            else:
                wo = v
            h, hw = hit(t, v), hit(t, wo)
            small = (abs(v - wo) / max(abs(wo), 1e-9) < TOL["ttr"]) if t["id"] == "ttr" else abs(v - wo) < TOL[t["id"]]
            good = (v < wo) == (t["better"] == "low")
            verdict = ("No agent here" if share == 0 else "Agent got it over the line" if h and not hw else
                       "Agent pulled it under" if hw and not h else "Hit, agent made no clear difference" if h and small else
                       "Hit, agent helped" if h and good else "Hit" if h else "Missed, agent made no clear difference" if small else
                       "Missed, agent narrowed the gap" if good else "Missed, agent widened the gap")
            row["cells"][t["id"]] = {"v": round(v, 2), "wo": round(float(wo), 2), "hit": bool(h), "hit_wo": bool(hw), "verdict": verdict}
        att.append(row)
    # ---- excavation: same ticket types, Q4, three groups
    common = ["Booking changes", "Pricing & fees", "Payouts & payments"]
    def stats(d):
        return {"n": int(len(d) * W), "min": round(float(d.human_min.mean()), 1), "res": round(float(d.res_h.median()), 1),
                "fcr": round(float(d.fcr.mean() * 100), 0), "csat": round(float(d.csat.mean()), 2), "esc": round(float(d.esc.mean() * 100), 1)}
    exc = {"types": common,
           "touched": stats(q4[(q4.ai_touched == 1) & q4.type.isin(common)]),
           "before": stats(df[(df.ai_live == 0) & (df.team.isin(treated)) & df.type.isin(common)]),
           "without": stats(q4[(q4.team == "Payments & Billing support") & q4.type.isin(common)])}
    exc_by_type = []
    for t in TYPES:
        a = q4[(q4.ai_touched == 1) & (q4.type == t)]; b = df[(df.ai_live == 0) & df.team.isin(treated) & (df.type == t)]
        if len(a) > 50:
            exc_by_type.append({"type": t, "touched": round(float(a.human_min.mean()), 1), "before": round(float(b.human_min.mean()), 1),
                                "resolved_by_ai": round(float(a.ai_resolved.mean() * 100), 0)})
    # ---- bottom-up: agent conversations with no ticket, matched by similarity
    rng2 = np.random.default_rng(5)
    convs = int(live.ai_resolved.sum() * 0.42 * W)  # resolved in the chat widget, never became a ticket
    known = int(live.ai_touched.sum() * W)
    amb = rng2.random(convs) < 0.18  # host has several active bookings
    score_ok = np.where(amb, rng2.random(convs) < 0.71, rng2.random(convs) < 0.96)
    matched = rng2.random(convs) < 0.93
    sim = {"known_links": known, "no_ticket": convs, "matched": int(matched.sum()),
           "right_known": 0.94, "right_unique": 0.96, "right_ambiguous": 0.71, "ambiguous_share": 0.18,
           "trusted": int((matched & ~amb).sum()), "leads": int((matched & amb).sum())}
    # ---- raised questions from attainment
    T = {t["id"]: t for t in TARGETS}
    cell = lambda s, k: next(r for r in att if r["scope"] == s)["cells"][k]
    fmt = lambda k, v: (f"{v:.1f} h" if k == "ttr" else f"{v:.0f}%" if k in ("fcr",) else f"{v:.1f}%" if k == "esc" else f"{v:+.0f}%" if k == "min" else f"{v:.2f}")
    raised = [{"q": "How much of our 200 human agents’ time did the AI agent free up?", "kw": ["free","capacity","headcount","200","reduce","fte","human agent","time","staff","save"], "tag": "Capacity", "a": "", "go": "sp-dept"}]
    over = [(s, k) for s in treated for k in T if cell(s, k)["verdict"] == "Agent got it over the line"]
    if over:
        s, k = over[0]; c = cell(s, k)
        raised.append({"q": f"Did the AI agent get the {s} team over its {T[k]['metric'].lower()} target?", "kw": ["over the line","emea","hit","reach"], "tag": "Hit thanks to the agent",
                       "a": f"Yes. The {s} team reached {fmt(k, c['v'])} against a goal of {fmt(k, T[k]['goal'])}; without the agent Gnocchi estimates {fmt(k, c['wo'])}, a miss.", "go": "sp-targets"})
    miss = [(s, k) for s in teams for k in T if not cell(s, k)["hit"]]
    apac = [k for s, k in miss if s == "APAC support"]
    if apac:
        k = apac[0]; c = cell("APAC support", k)
        raised.append({"kw": ["apac","asia","miss","slow"], "q": f"The APAC support team missed the {T[k]['metric'].lower()} target. Was the AI agent part of the problem?", "tag": "Missed",
                       "a": f"No. The agent went live for APAC support only in September; it narrowed the gap ({fmt(k, c['wo'])} without it, {fmt(k, c['v'])} with it) but APAC support started from the slowest queue and had only one quarter with the agent.", "go": "sp-targets"})
    raised[0]["a"] = f"About {fte_run:.0f} of 200 agents’ handling time at the Q4 run rate ({fte_year:.0f} averaged over 2025, as teams went live), from {-dept['human_min']['est']:.1f} fewer human minutes per ticket. The Payments & Billing support team, without the agent, saw none of it."
    c = cell("Department", "fcr")
    raised.append({"kw": ["first-contact","fcr","first contact","70%"], "q": "First-contact resolution missed 70% across the department. How far did the AI agent get us?", "tag": "Missed",
                   "a": f"Most of the way: {c['v']:.0f}% with the agent, about {c['wo']:.0f}% without it. The Onboarding support team passed 70%; the rest stalled on payout and dispute tickets the agent can’t close.", "go": "sp-targets"})
    worst = min(by_type.items(), key=lambda kv: -kv[1][0])
    best = max(by_type.items(), key=lambda kv: -kv[1][0])
    raised.append({"q": "Which ticket types is the agent good at, and where should it hand off sooner?", "kw": ["ticket type","type","good at","hand off","dispute","payout","booking"], "tag": "Ticket types",
                   "a": f"Best on {best[0].lower()}: {-best[1][0]:.1f} fewer human minutes per ticket. On {worst[0].lower()} and guest disputes it saves almost nothing ({-worst[1][0]:.1f} min) and costs CSAT, so route those to a person straight away.", "go": "sp-where"})
    sb = sorted(by_shift.items(), key=lambda kv: kv[1][0])
    raised.append({"q": "Does the night shift get more from the agent than the day shift?", "kw": ["night","shift","weekend","evening"], "tag": "Shifts",
                   "a": f"Yes. {sb[0][0]} saves {-sb[0][1][0]:.1f} human minutes per ticket, {sb[-1][0].lower()} {-sb[-1][1][0]:.1f}: at night the agent answers more first contacts while fewer people are on.", "go": "sp-where"})
    c = cell("Department", "csat")
    raised.append({"kw": ["csat","satisfaction","slipping","happy","host"], "q": "Is host CSAT slipping where the agent answers first?", "tag": "Hit" if c["hit"] else "Missed",
                   "a": f"Not overall: the agent moves department CSAT by {('under 0.01' if abs(dept['csat']['est']) < 0.01 else format(dept['csat']['est'], '+.2f'))} points, so the 4.26 against a 4.5 goal was a miss before it arrived. But on guest disputes CSAT drops {-by_type_csat['Guest disputes & damage'][0]:.2f} points when the agent answers first.", "go": "sp-where"})
    pay_types = df[df.team == "Payments & Billing support"].type.value_counts(normalize=True)
    gain = -sum(pay_types.get(t, 0) * by_type[t][0] for t in TYPES)
    pb_vol = int((q4.team == "Payments & Billing support").sum() * 4 * W)
    raised.append({"q": "The Payments & Billing support team hasn’t launched the agent. What would it gain?", "kw": ["payments","billing","launch","roll out","not live","without"], "tag": "Not live",
                   "a": f"Less than other teams: its tickets are mostly payouts and pricing, where the agent saves about {gain:.1f} minutes per ticket, roughly {gain * pb_vol / 60 / FTE_HOURS:.1f} agents’ time a year. Start with pricing questions only.", "go": "sp-dig"})
    out = {
        "name": "Support", "crumb": "Reports / AI impact / Support org · FY2025",
        "company": "A hospitality platform for small property owners",
        "lead": "Gnocchi read the ticketing system, the support targets and the AI agent’s conversation logs. The agent answers hosts first and hands what it can’t solve to one of 200 human agents in six support teams.",
        "agent": "AI first-line agent", "headcount": 200, "tickets": int(len(df) * W),
        "teams": [{"team": t, "headcount": TEAMS[t][0], "live": TEAMS[t][1]} for t in teams],
        "targets": TARGETS, "attainment": att, "dept": dept, "base_min": round(float(base_min), 1),
        "fte_run": round(fte_run, 1), "fte_year": round(fte_year, 1),
        "by_team": by_team, "by_shift": by_shift, "by_type": by_type, "by_type_csat": by_type_csat,
        "exc": exc, "exc_by_type": exc_by_type, "sim": sim, "raised": raised,
        "inventory": [
            {"name": "AI first-line agent", "kind": "Bought", "type": "Direct · agent", "writes": "First reply, resolution or hand-off summary on the ticket", "cost": 180000},
            {"name": "Reply copilot", "kind": "Bought", "type": "Indirect · assists people", "writes": "Draft marked AI-drafted", "cost": 64000},
            {"name": "KB article summarizer", "kind": "Built", "type": "Indirect · material", "writes": "Summary attached to KB link", "cost": 18000}],
        "decisions": [
            ["AI first-line agent", "Expand, with rules", "Keep it first on bookings, account and listing tickets; route guest disputes straight to people."],
            ["Payments & Billing support team", "Pilot on pricing only", "Payout tickets gain little; pricing questions do."],
            ["Night & weekend support shift", "Re-plan staffing", "The agent covers most first contacts at night; move hours to the day peak."],
            ["KB article summarizer", "Fold into the KB tool", "Duplicates the knowledge-base tool’s own summaries; $18K a year."],
            ["Reply copilot", "Test", "Its lift is mixed into the agent’s hand-offs; a six-week holdout separates them."]],
        "truth": {"min_effect_live_mean": round(truth_min, 1)},
    }
    OUT.write_text(json.dumps(out, indent=1, default=float))
    print("dept", {k: round(v["est"], 3) for k, v in dept.items()}, "fte_run", round(fte_run, 1), "fte_year", round(fte_year, 1))
    print("by_type", {k: round(v[0], 1) for k, v in by_type.items()})
    print("by_shift", {k: round(v[0], 1) for k, v in by_shift.items()})
    print("by_team", {k: round(v[0], 1) for k, v in by_team.items()})
    for r in att: print(r["scope"], {k: (c["v"], c["wo"], c["verdict"]) for k, c in r["cells"].items()})
    for q in raised: print("Q:", q["q"], "\n  A:", q["a"])


if __name__ == "__main__":
    main()
