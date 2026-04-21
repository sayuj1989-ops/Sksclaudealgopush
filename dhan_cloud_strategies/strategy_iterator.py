"""
strategy_iterator.py — Anthropic-SDK-driven research loop for MCX_GOLDM.

WHY THIS LIVES LOCAL, NOT IN A MANAGED AGENT
    SEBI mandates static IP whitelisting for Dhan API trading. Anthropic Managed
    Agents run on a GCP NAT pool (~60 dynamic egress IPs), so they cannot place
    live orders. This script keeps the research loop local and lets Dhan Cloud
    Beta (single hosted IP, already whitelisted) remain the execution layer.

WHAT IT DOES
    1. Runs the current MCX_GOLDM backtest (imports it — no stdout parsing).
    2. Sends the summary + current params to Claude via the Anthropic SDK,
       using tool_use to force a STRUCTURED parameter proposal.
    3. Optionally re-runs the backtest with the proposed overrides (monkey-
       patched onto the backtest module — the live MCX_GOLDM_ST.py is NEVER
       touched by this script).
    4. In --iterate mode, repeats up to N times; stops if gates pass OR Claude
       emits converged=true.

SAFETY
    - Never writes to live strategy files. Proposals are printed + saved to
      /tmp/goldm_proposals.json.
    - Never calls the Dhan API.
    - Fixed instrument, session, cost model — Claude can only move 6 params.

USAGE
    export ANTHROPIC_API_KEY=sk-ant-...
    python3 strategy_iterator.py --mode propose          # one-shot
    python3 strategy_iterator.py --mode iterate -n 5     # auto-loop up to 5x
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import anthropic
import yfinance as yf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import MCX_GOLDM_backtest as bt  # noqa: E402

# --- Which constants Claude is allowed to move ------------------------------
TUNABLE_PARAMS = [
    "ST_PERIOD",
    "ST_MULTIPLIER",
    "ATR_PERIOD",
    "VOL_THRESH",
    "SL_ATR_MULT",
    "TP_ATR_MULT",
]

# --- Structured tool the model must call -----------------------------------
PROPOSE_TOOL = {
    "name": "propose_strategy_update",
    "description": (
        "Propose parameter changes for the MCX_GOLDM Supertrend strategy. "
        "Set converged=true ONLY if you believe further parameter tuning "
        "cannot meet the gates (PF>=2, DD<=10%, Sharpe>=2, WR>=45%, N>=50)."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "analysis": {
                "type": "string",
                "description": "2–4 sentence diagnostic. Cite exits_breakdown, PF, DD from the summary.",
            },
            "converged": {
                "type": "boolean",
                "description": "True iff further parameter tuning is futile (structural mismatch).",
            },
            "parameter_changes": {
                "type": "object",
                "description": "New values for parameters you want to change. Omit keys to keep current values.",
                "properties": {
                    "ST_PERIOD":     {"type": "integer", "minimum": 3,  "maximum": 30},
                    "ST_MULTIPLIER": {"type": "number",  "minimum": 1.0, "maximum": 5.0},
                    "ATR_PERIOD":    {"type": "integer", "minimum": 5,  "maximum": 30},
                    "VOL_THRESH":    {"type": "number",  "minimum": 0.8, "maximum": 3.0},
                    "SL_ATR_MULT":   {"type": "number",  "minimum": 0.5, "maximum": 3.0},
                    "TP_ATR_MULT":   {"type": "number",  "minimum": 1.0, "maximum": 6.0},
                },
                "additionalProperties": False,
            },
            "rationale": {
                "type": "string",
                "description": "Why these specific values. Be quantitative.",
            },
            "predicted_pf": {"type": "number"},
            "predicted_dd_pct": {"type": "number"},
        },
        "required": ["analysis", "converged", "parameter_changes", "rationale"],
    },
}

SYSTEM_PROMPT = """You are a quant research assistant helping a SEBI-registered \
retail trader (Dhan broker) iterate on an MCX Gold Mini Supertrend strategy on \
15-minute bars during the COMEX overlap session (17:30–22:30 IST).

NON-NEGOTIABLE GATES:
  Profit Factor >= 2.0
  Max Drawdown  <= 10.0%
  Sharpe Ratio  >= 2.0
  Win Rate      >= 45.0%
  Trades        >= 50

DIAGNOSTIC RULES:
  - If exits_breakdown['EOD'] / total_trades > 0.4, the timeframe is too slow
    for the 5-hour session — trades can't reach TP before forced close.
    Remedy: tighter TP_ATR_MULT, or switch archetype (flag converged=true).
  - If win_rate < 35% on RRR >= 2, the signal has negative edge. Flag
    converged=true — don't waste iterations re-tuning a broken signal.
  - If max_drawdown > 15%, reduce SL_ATR_MULT or raise VOL_THRESH to
    suppress entries in chop.

You MUST respond by calling the propose_strategy_update tool. Do not return \
plain text. Be quantitative — cite specific numbers from the summary."""


# --- Core helpers -----------------------------------------------------------

def load_data():
    """Fetch the 15m GC=F data once per run (yfinance is slow)."""
    df = yf.download("GC=F", period="60d", interval="15m",
                     progress=False, auto_adjust=False)
    import pandas as pd
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def current_params() -> dict:
    return {k: getattr(bt, k) for k in TUNABLE_PARAMS}


def run_with_overrides(df, overrides: dict) -> tuple[dict, dict]:
    """Monkey-patch tunable constants on the module, run backtest, restore."""
    saved = {k: getattr(bt, k) for k in overrides}
    try:
        for k, v in overrides.items():
            setattr(bt, k, v)
        _, summary = bt.run_backtest(df, verbose=False)
        all_pass, gate_results = bt.check_gates(summary)
        return summary, {"all_pass": all_pass, "results": {
            k: {"pass": v[0], "detail": v[1]} for k, v in gate_results.items()
        }}
    finally:
        for k, v in saved.items():
            setattr(bt, k, v)


def ask_claude(client, params: dict, summary: dict, gates: dict,
               history: list[dict]) -> dict:
    """Send current state to Claude; return parsed tool_input dict."""
    user_payload = {
        "current_parameters": params,
        "backtest_summary": summary,
        "gate_check": gates,
        "prior_iterations": history[-3:],  # last 3 attempts for context
    }
    msg = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        tools=[PROPOSE_TOOL],
        tool_choice={"type": "tool", "name": "propose_strategy_update"},
        messages=[{
            "role": "user",
            "content": (
                "Here is the current strategy state. Propose an improvement "
                "by calling propose_strategy_update.\n\n"
                + json.dumps(user_payload, indent=2, default=str)
            ),
        }],
    )
    for block in msg.content:
        if block.type == "tool_use" and block.name == "propose_strategy_update":
            return block.input
    raise RuntimeError(f"Model did not call the tool. Stop reason: {msg.stop_reason}")


# --- Reporting --------------------------------------------------------------

def print_proposal(iter_num: int, proposal: dict, params_before: dict):
    print("\n" + "=" * 70)
    print(f"ITER {iter_num}: PROPOSAL FROM CLAUDE")
    print("=" * 70)
    print(f"converged: {proposal.get('converged')}")
    print(f"analysis:  {proposal.get('analysis')}")
    print(f"rationale: {proposal.get('rationale')}")
    print(f"predicted: PF={proposal.get('predicted_pf')} "
          f"DD={proposal.get('predicted_dd_pct')}%")
    changes = proposal.get("parameter_changes") or {}
    if changes:
        print("diff:")
        for k, v in changes.items():
            old = params_before.get(k, "—")
            print(f"  {k:16s} {old}  ->  {v}")
    else:
        print("diff: (no parameter changes)")


def print_result(summary: dict, gates: dict):
    print("\nBACKTEST RESULT:")
    for k in ("trades", "win_rate_pct", "profit_factor", "sharpe_ratio",
              "max_drawdown_pct", "total_return_pct"):
        print(f"  {k:20s} {summary.get(k)}")
    print(f"  exits_breakdown      {summary.get('exits_breakdown')}")
    print(f"  all_gates_pass       {gates['all_pass']}")


# --- Stopping condition (5-line function — you should own this) ------------
# TODO: implement should_continue(). See prompt at the bottom of this file.

def should_continue(iter_num: int, max_iters: int, gates: dict,
                    proposal: dict, history: list[dict]) -> bool:
    """Return True to run another iteration, False to stop.

    Called AFTER applying the iteration's backtest. You decide the policy.

    Inputs:
      iter_num    : iterations completed so far (1-indexed)
      max_iters   : user-supplied ceiling from --iterate N
      gates       : dict from run_with_overrides(); gates['all_pass'] is bool
      proposal    : Claude's proposal that generated the latest backtest
                    (has 'converged' key)
      history     : list of prior {params, summary, gates, proposal} dicts

    Return False if: gates pass, Claude converged, iteration cap hit, or you
    detect oscillation / stagnation. Return True otherwise.
    """
    if gates["all_pass"]:
        return False                          # gates passed — done
    if iter_num >= max_iters:
        return False                          # hit iteration cap
    if proposal.get("converged"):
        return False                          # Claude flagged no edge
    # Stagnation guard: stop if last 3 PF values are within ±0.05
    if len(history) >= 3:
        recent_pfs = [h["summary"].get("profit_factor", 0) for h in history[-3:]]
        if max(recent_pfs) - min(recent_pfs) < 0.05:
            return False
    return True


# --- Entrypoint -------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["propose", "iterate"], default="propose")
    ap.add_argument("-n", "--max-iters", type=int, default=5)
    ap.add_argument("--out", default="/tmp/goldm_proposals.json")
    args = ap.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY before running.")

    print("Loading 60d of 15m GC=F data (yfinance)...")
    df = load_data()
    print(f"  {len(df)} bars from {df.index[0]} to {df.index[-1]}")

    client = anthropic.Anthropic()
    history: list[dict] = []
    params = current_params()

    # Iter 0: baseline
    print("\n--- Iter 0: baseline backtest with current params ---")
    print(json.dumps(params, indent=2))
    summary, gates = run_with_overrides(df, {})
    print_result(summary, gates)
    if gates["all_pass"]:
        print("\nGates already pass. Nothing to do.")
        return

    iter_num = 0
    while True:
        iter_num += 1
        proposal = ask_claude(client, params, summary, gates, history)
        print_proposal(iter_num, proposal, params)

        if proposal.get("converged"):
            print("\nClaude flagged converged=true. Stopping.")
            break

        overrides = proposal.get("parameter_changes") or {}
        if not overrides:
            print("\nNo parameter changes proposed; stopping to avoid loop.")
            break

        new_params = {**params, **overrides}
        summary, gates = run_with_overrides(df, new_params)
        print_result(summary, gates)

        history.append({
            "iter": iter_num,
            "params": new_params,
            "summary": summary,
            "gates": gates,
            "proposal": proposal,
        })
        params = new_params

        if args.mode == "propose":
            break  # one-shot: one proposal + one validation run

        if not should_continue(iter_num, args.max_iters, gates, proposal, history):
            break

    Path(args.out).write_text(json.dumps(history, indent=2, default=str))
    print(f"\nHistory written: {args.out}")
    print(f"\nFINAL STATUS: {'PASS' if gates['all_pass'] else 'FAIL'}")
    if not gates["all_pass"]:
        print("MCX_GOLDM_ST.py was NOT modified. Review history to decide next step.")


if __name__ == "__main__":
    main()
