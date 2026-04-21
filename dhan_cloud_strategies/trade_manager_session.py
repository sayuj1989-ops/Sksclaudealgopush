"""
trade_manager_session.py — Send a task to the MCX/NSE Master Trade Manager agent.

CORRECT SDK PATTERN (anthropic 0.94.1):
    session = client.beta.sessions.create(
        agent=agent_id,              # string ID
        environment_id=env_id,       # REQUIRED — provides dhanhq + yfinance
        title=...,
    )
    # Stream FIRST, then send — prevents race condition with early events
    with client.beta.sessions.events.stream(session.id) as stream:
        client.beta.sessions.events.send(
            session.id,
            events=[{"type": "user.message", "content": [{"type": "text", "text": msg}]}]
        )
        for event in stream:
            ...

SEBI COMPLIANCE NOTE:
    This agent runs on dynamic GCP IPs and CANNOT place live orders.
    Live execution runs on your VPS (static IP, registered with Dhan).
    When you ask the agent for a "live strategy", it produces a .py file
    you deploy on the VPS — it does not call Dhan APIs itself.

USAGE:
    export ANTHROPIC_API_KEY=sk-ant-...

    python3 trade_manager_session.py --template goldm_review
    python3 trade_manager_session.py --template new_strategy
    python3 trade_manager_session.py --template portfolio_review
    python3 trade_manager_session.py "Propose a Donchian breakout strategy for MCX Gold"
    python3 trade_manager_session.py --task task_file.txt
    python3 trade_manager_session.py --interactive
    python3 trade_manager_session.py --list-templates
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import httpx
from anthropic import Anthropic

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "trade_manager_agent_config.json"
LOG_DIR = HERE / "agent_logs"
IST = timezone(timedelta(hours=5, minutes=30))

# ─── Built-in task templates ───────────────────────────────────────────────

TASK_TEMPLATES = {
    "goldm_review": """\
CONTEXT: This is an INDIAN MARKET system. The instrument is MCX GOLDM — India's
gold mini contract traded on the Multi Commodity Exchange (MCX), denominated in
INR, lot size 100g. It trades during the COMEX overlap session 17:30–22:30 IST.
yfinance proxy: GC=F (COMEX gold futures). This is correct — GOLDM's price
discovery happens on COMEX and the MCX contract mirrors it in INR.

TASK: Review the current MCX_GOLDM Supertrend strategy (v2: 15-min bars,
Supertrend(7,2), SL=1×ATR, TP=2×ATR, COMEX session 17:30–22:30 IST).

Last known backtest results (60-day window):
  Profit Factor : ~1.12 (gross)  — negative net after 0.10R/trade cost
  Win Rate      : ~37.5%
  Max Drawdown  : ~6.84R
  EOD exits     : ~32.5%
  Trades        : 40 in 60 days  (below 50-trade gate)
  Hurst H       : 0.5488 overall; 0.5955 mean on rolling-200 windows
  Trending sessions (H>0.55): ~79% of rolling windows

REQUIRED STEPS (follow in order):
1. India macro scan: India VIX, Nifty50 direction, FII/DII flows today.
2. MCX commodity scan: MCX gold price + DXY direction.
3. Regime analysis: run Hurst(20)/Hurst(50) + ADX(14) on 60d 15m GC=F COMEX bars.
4. Archetype verdict: given the regime, is Supertrend the right tool?
5. Concrete proposal: either new parameter set OR alternative archetype.
   Must include: full parameter diff (old→new), predicted PF, predicted DD.
6. Run the backtest in bash. Show gate check results.
7. Print the complete deployment-ready strategy .py file to stdout.
""",

    "new_strategy": """\
Propose a NEW intraday strategy for MCX GOLDM meeting all gates:
    Profit Factor >= 2.0, Sharpe >= 2.0, Max DD <= 10%, WR >= 45%, N >= 50

Constraints:
  - Instrument: MCX GOLDM (proxy: GC=F on yfinance)
  - Timeframe: 15-min or 5-min bars
  - Session: COMEX overlap 17:30–22:30 IST only (no overnight exposure)
  - Lot size: 100 grams | Capital: ₹19,14,472
  - Position risk: 1% of capital per trade (ATR-based sizing)
  - Cost model: 0.1% round-trip (mandatory)
  - Delivery: code ready for VPS cron deployment via dhanhq

Steps:
  1. Choose archetype (with regime rationale)
  2. Run backtest on 60d of 15m GC=F data
  3. Show gate check results
  4. Output the complete strategy .py file
""",

    "portfolio_review": """\
Full portfolio review for the sksoopenalgo deployed strategy stack.

Currently deployed (Dhan Cloud Beta / VPS):
  MCX_CRUDE_ST    — Supertrend(7,3), 5-min, 09:05–23:20 IST
  MCX_NATGAS_ST   — Supertrend(7,3), 5-min, 09:05–23:20 IST
  VWAP_SBIN       — VWAP crossover, 5-min, 09:20–15:15 IST
  VWAP_RELIANCE   — VWAP crossover, 5-min, 09:20–15:15 IST
  VWAP_HDFCBANK   — VWAP crossover, 5-min, 09:20–15:15 IST
  EQ_JUNIORBEES   — EMA(21/89)+ADX+RSI, 1-hour, 10:20–15:15 IST

Capital: ₹19,14,472 (max 30% per strategy, 60% total deployed)

Analyse:
1. Correlation risk (which strategies are highly correlated?)
2. Regime coverage (trending / mean-reversion / volatility gaps)
3. Session coverage (any dangerous overlap during high-vol windows?)
4. One new strategy that maximises diversification value
5. Any strategy that should be retired based on archetype / regime fit
""",

    "hurst_analysis": """\
Run a Hurst exponent analysis on the following instruments using 15-min
yfinance data (60 days):
  GC=F  (MCX GOLDM proxy)
  CL=F  (MCX CRUDEOIL proxy)
  NG=F  (MCX NATGAS proxy)
  ^NSEI (NIFTY50)

For each:
  1. Compute Hurst(20), Hurst(50), Hurst(100) on close prices
  2. Regime classification: H>0.55=trending, H<0.45=mean-revert, else=noise
  3. ADX(14) confirmation: trending regime requires ADX>25
  4. Recommend: trend-follow, mean-reversion, or no-trade for each symbol

Output: a table + strategy implications for each instrument.
""",

    "ml_regime_classifier": """\
Design a regime classifier for NSE intraday strategies using LightGBM.

Requirements (from personal edge principles):
  Features: Hurst(20), ADX(14), ATR_ratio (ATR/20-bar ATR mean),
            realized_vol_ratio, RSI(14), price_vs_VWAP, day_of_week,
            session_minute_from_open
  Target: regime label (TRENDING / MEAN_REVERTING / HIGH_VOL / LOW_VOL)
  Minimum 500 labeled examples before training
  Evaluation: out-of-sample Sharpe of strategies conditioned on ML signals
  Retrain cadence: monthly rolling 6-month window

Deliver:
  1. Feature engineering code (yfinance data → feature matrix)
  2. Labeling function (rules-based labels from Hurst + ADX + vol)
  3. LightGBM training + evaluation pipeline
  4. Integration shim: takes a live bar dict → returns regime label
  5. Inline this shim into MCX_CRUDE_ST.py as a gate filter
""",

    "nifty_sector_rotation": """\
Monthly sector rotation analysis on Nifty sectoral indices.

Use NIFTY_SECTORS from indian_markets_lib.py — it contains yfinance tickers for
AUTO, BANK, IT, PHARMA, METAL, FMCG, ENERGY, REALTY, PSUBANK, FINSERVICE.

Steps:
  1. Pull 60d of daily close for each sector + NIFTY50 (^NSEI) via yfinance.
  2. Compute 20d relative strength: (sector_20d_return - nifty_20d_return).
  3. Rank sectors by 20d RS.
  4. Also compute 60d momentum and 5d momentum to detect reversals.
  5. Recommend LONG top-2 sectors, AVOID bottom-2.
  6. For retail execution, map to sector ETFs:
       AUTO → AUTOBEES     BANK → BANKBEES      IT → ITBEES
       PHARMA → PHARMABEES  METAL → (no liquid ETF; use HINDALCO + JSW)
       FMCG → FMCGIETF     ENERGY → CPSEETF     FINSERVICE → FINIETF

Output: a rebalance plan with allocation % per sector + rationale tying to
India VIX level and FII flow today.
""",

    "pair_trading_screen": """\
Re-run cointegration on the 9 canonical NSE pairs from indian_markets_lib.py
CANONICAL_PAIRS list.

Steps:
  1. Import CANONICAL_PAIRS and DHAN_SECURITY_IDS from indian_markets_lib.
  2. Fetch 75d of daily close for each symbol via yfinance (.NS suffix).
  3. For each pair:
       • OLS regression y = beta × x; get spread = y - beta×x
       • ADF test for cointegration (statsmodels.tsa.stattools.adfuller)
       • Half-life of mean reversion (regression on lagged spread)
       • Current z-score of spread (vs 20d mean/std)
  4. Rank pairs by: (a) cointegration p < 0.05, (b) half-life < 20 sessions,
     (c) |current z-score| between 1.5 and 3.0.
  5. Recommend top-3 pairs with entry z-score > 2.0 today.

Output: ranked table + current z-scores + entry/exit levels.
""",

    "event_day_plan": """\
An event is today or tomorrow. Build a per-strategy action plan.

Specify the event (the user will tell you):
  RBI MPC / Budget / Expiry Thursday / FOMC overnight / quarterly results /
  GST Council / index rebalancing / Fed minutes / US CPI / US NFP

For each deployed strategy (see STRATEGY ZOO in your system prompt):
  • PAUSE: strategy goes flat, close open positions at event-1 hour
  • REDUCE: strategy runs at 50% size
  • HOLD: strategy runs normally but with widened stops (+30%)
  • EMPHASIZE: strategy size up to 120% (rare — only if event favours it)

Standard rules (cite these in your recommendation):
  • RBI MPC day: pause all NSE_FNO, reduce NSE_EQ 50%
  • Budget Feb 1: halve all sizes, skip NSE_FNO entirely
  • Expiry Thursday: avoid new NSE_FNO long-premium after 11:00 IST
  • FOMC overnight: reduce MCX GOLDM COMEX-session sizes 50%
  • Quarterly earnings: pause individual stock F&O + VWAP_* for that stock

Output: a table {strategy, action, rationale, revert-time}.
""",

    "pcr_max_pain_scan": """\
Run options analytics for NIFTY and BANKNIFTY current-week expiry.

Steps:
  1. web_search for current NSE option chain:
       "NIFTY option chain today current expiry NSE"
       "BANKNIFTY option chain today current expiry NSE"
     Extract total Call OI and Put OI per strike.
  2. Compute PCR = total_put_OI / total_call_OI. Flag extremes:
       < 0.8  = over-bullish (contrarian short bias)
       > 1.3  = over-bearish (contrarian long bias)
       0.9-1.1 = neutral
  3. Compute Max Pain strike: strike where total pain (put OI × (strike-spot)
     + call OI × (spot-strike), clipped to >=0) is minimum.
  4. Distance from spot to Max Pain — index typically drifts toward Max Pain
     on Tue-Thu of expiry week.
  5. Strike skew: ATM call IV vs put IV (if available).

Output: directional bias + a specific short-premium strategy (short ATM
straddle, short strangle at 1-SD strikes) IF PCR is extreme. Include strike
selection, lot sizing (Nifty lot=25, BankNifty lot=15), and invalidation level.
""",

    "portfolio_correlation": """\
Cross-strategy correlation check.

Steps:
  1. For each DEPLOYED strategy (see STRATEGY ZOO), simulate last 60d of
     trade returns using the strategy's backtest module (run it in bash).
     Deployed: MCX_CRUDE_ST, MCX_NATGAS_ST, VWAP_SBIN, VWAP_RELIANCE,
               VWAP_HDFCBANK, EQ_04_JUNIORBEES_V8.
  2. Align returns on a daily grid (sum intra-day P&L to daily).
  3. Compute pairwise correlation matrix of daily returns.
  4. Flag any pair with |ρ| > 0.7 — over-concentrated risk.
  5. Compute portfolio-level metrics:
       • Combined Sharpe (sum of daily returns)
       • Combined max drawdown
       • Diversification ratio = sum(individual vols) / portfolio vol
       Ratio < 1.3 = poor diversification.
  6. Recommend which strategy to reduce if correlation is too high,
     prioritising keeping the one with higher Sharpe.

Output: correlation matrix + table of flagged pairs + reduction plan.
""",
}

# ─── Helpers ───────────────────────────────────────────────────────────────

def load_config() -> dict:
    if not CONFIG_PATH.exists():
        sys.exit(
            f"No agent config found at {CONFIG_PATH}.\n"
            "Run trade_manager_setup.py first."
        )
    return json.loads(CONFIG_PATH.read_text())


LIB_PATH   = HERE / "indian_markets_lib.py"
STATE_PATH = HERE / "SESSION_STATE.md"

# ─── Obsidian vault integration ────────────────────────────────────────────
# Saves every session as a proper Obsidian note with frontmatter + tags +
# wikilinks, and auto-appends SESSION_FINDINGS to specialised log notes.
OBSIDIAN_VAULT = Path.home() / "Documents" / "Obsidian Vault" / "Trade Manager"
OBSIDIAN_SESSIONS     = OBSIDIAN_VAULT / "Sessions"
OBSIDIAN_REGIME_LOG   = OBSIDIAN_VAULT / "Regime Log"
OBSIDIAN_QUESTIONS    = OBSIDIAN_VAULT / "Research Questions"
OBSIDIAN_FAILED       = OBSIDIAN_VAULT / "Failed Archetypes"
OBSIDIAN_MACRO        = OBSIDIAN_VAULT / "Macro Snapshots"


def load_bootstrap_block() -> str:
    """Build a bootstrap section that ships the shared library + session state
    into the agent's sandbox. Without this, the agent can't `from
    indian_markets_lib import *` and falls back to reimplementing indicators.

    Sandbox-ephemeral-safe: the agent writes to `/tmp/` and imports from there.
    """
    parts: list[str] = ["[BOOTSTRAP — do this SILENTLY before starting the task]"]

    if LIB_PATH.exists():
        lib_src = LIB_PATH.read_text()
        parts.append(
            f"\nSTEP 1: Write this file to /tmp/indian_markets_lib.py then\n"
            f"`sys.path.insert(0, '/tmp')` before any `from indian_markets_lib import *`.\n"
            f"The library contains canonical atr/adx/rsi/vwap/hurst/classify_regime/\n"
            f"check_gates/DHAN_SECURITY_IDS/CANONICAL_PAIRS/NIFTY_SECTORS.\n\n"
            f"```python\n# /tmp/indian_markets_lib.py\n{lib_src}\n```"
        )
    else:
        parts.append("\nNOTE: indian_markets_lib.py not found locally — skipping.")

    if STATE_PATH.exists():
        state_src = STATE_PATH.read_text()
        parts.append(
            f"\nSTEP 2: Save this to /tmp/SESSION_STATE.md — READ-ONLY reference\n"
            f"for your analysis. Cite it when relevant (e.g. 'per SESSION_STATE,\n"
            f"MCX_GOLDM_ST failed on 2026-04-14 — not re-testing'). At session end,\n"
            f"append a ## SESSION_FINDINGS block to your final response.\n\n"
            f"```markdown\n{state_src}\n```"
        )

    # STEP 3: inject live operational state from EC2 (Tier 1 visibility)
    live_state = _fetch_live_state_from_ec2()
    if live_state:
        parts.append(
            "\nSTEP 3: LIVE OPERATIONAL STATE (pulled from EC2 magenta "
            f"{_ec2_host()} via SSH). Reason over THIS data, not stale backtests.\n"
            f"Current static IP must be 13.206.130.193 (SEBI-whitelisted).\n\n"
            f"```json\n{live_state}\n```\n\n"
            "Interpretation rules:\n"
            "  • `static_ip` must equal `expected_static_ip`. If not, ABORT and alert.\n"
            "  • `kill_switch_active=true` → system is HALTED. Advise human action only.\n"
            "  • `drawdown.tier` is one of NORMAL | WARN_CUT_25 | REDUCE_50 | HALT.\n"
            "    Reduce/halt tiers block new deployments (MCP will refuse anyway).\n"
            "  • `timers[].raw_line` shows systemctl status per strategy.\n"
            "  • `strategy_logs[unit]` is the last ~80 lines — scan for errors + trade outcomes.\n"
            "  • `dhan.positions` and `dhan.funds` are AUTHORITATIVE for current exposure.\n"
        )
    else:
        parts.append(
            "\nSTEP 3: Live state fetch from EC2 FAILED (timeout or SSH issue).\n"
            "Proceeding without real-time operational visibility. Flag this in\n"
            "your response — you have no authoritative view of deployed state.\n"
        )

    parts.append(
        "\nSTEP 4: Confirm bootstrap succeeded with ONE bash line:\n"
        "  python3 -c \"import sys; sys.path.insert(0,'/tmp'); "
        "from indian_markets_lib import atr, classify_regime, GATES, DHAN_SECURITY_IDS; "
        "print('lib OK', len(DHAN_SECURITY_IDS), 'IDs')\"\n"
        "Only after this prints 'lib OK' should you begin the task below.\n"
    )

    return "\n".join(parts)


def _ec2_host() -> str:
    return os.environ.get("SKSOO_EC2_HOST", "13.206.130.193")


def _ec2_ssh_key() -> str:
    return os.environ.get(
        "SKSOO_SSH_KEY",
        str(Path.home() / ".ssh" / "openalgo-ec2-20260402-215320.pem"),
    )


def _fetch_live_state_from_ec2() -> str | None:
    """SSH to EC2 and run collect_live_state.py. Returns JSON string or None."""
    import subprocess
    key = _ec2_ssh_key()
    if not Path(key).exists():
        return None
    try:
        r = subprocess.run(
            [
                "ssh", "-n", "-i", key,
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", "ConnectTimeout=8",
                f"ec2-user@{_ec2_host()}",
                "python3 ~/sksoopenalgo/scripts/live_state/collect_live_state.py "
                "--log-lines 60 2>/dev/null",
            ],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode == 0 and r.stdout.strip():
            # Truncate if absurdly long
            out = r.stdout.strip()
            if len(out) > 18000:
                return out[:18000] + "\n[TRUNCATED — too large for bootstrap]"
            return out
    except Exception:
        pass
    return None


def build_task_message(task_text: str, include_bootstrap: bool = True) -> str:
    now_ist = datetime.now(tz=IST)
    header = (
        f"[MCX/NSE MASTER TRADE MANAGER TASK]\n"
        f"Time (IST): {now_ist.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Capital: ₹19,14,472 | Broker: Dhan | Execution: Dhan Cloud Beta (SEBI compliant)\n"
        f"Note: You are the RESEARCH layer. Orders deploy via Dhan Cloud Beta.\n\n"
    )
    bootstrap = (load_bootstrap_block() + "\n\n") if include_bootstrap else ""
    task = f"--- TASK ---\n{task_text.strip()}\n"
    return header + bootstrap + task


def save_log(title: str, output: str) -> None:
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(tz=IST).strftime("%Y-%m-%d_%H%M")
        log_file = LOG_DIR / f"tm_{ts}_{title[:20].replace(' ','_')}.log"
        log_file.write_text(output)
        print(f"\nLog saved: {log_file}")
    except OSError as e:
        print(f"WARN: Log write failed ({e}). Output preserved in stdout.")


# ─── Obsidian vault writer ─────────────────────────────────────────────────

_FINDING_RE = __import__("re").compile(
    r"^-\s*(?P<kind>NEW_METRIC|REGIME_OBSERVATION|RESEARCH_ANSWER|"
    r"FAILED_ARCHETYPE|OPEN_QUESTION|MACRO_NOTE)\s*:\s*(?P<body>.+)$",
    __import__("re").MULTILINE,
)


def _slugify(text: str, max_len: int = 50) -> str:
    """Lowercase, replace non-alnum with hyphen; safe for filenames."""
    import re
    s = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip()).strip("-").lower()
    return s[:max_len] or "untitled"


def _extract_findings(output: str) -> list[tuple[str, str]]:
    """Parse the `## SESSION_FINDINGS` block; return [(kind, body), ...]."""
    # Find the SESSION_FINDINGS section (any case, any heading level)
    import re
    m = re.search(
        r"##+\s*SESSION[_ ]FINDINGS.*?$(?P<body>[\s\S]*?)(?=\n##+\s|\Z)",
        output, re.IGNORECASE | re.MULTILINE,
    )
    if not m:
        return []
    body = m.group("body")
    return [(mm.group("kind"), mm.group("body").strip())
            for mm in _FINDING_RE.finditer(body)]


def _append_to_log(path: Path, heading: str, bullets: list[str]) -> None:
    """Create the log note if absent, then append today's bullets under a
    date-stamped heading."""
    path.parent.mkdir(parents=True, exist_ok=True)
    date = datetime.now(tz=IST).strftime("%Y-%m-%d")
    if not path.exists():
        path.write_text(
            f"---\ntype: log\ncreated: {date}\ntags: [trade-manager, log]\n---\n\n"
            f"# {heading}\n\nRolling log. Append-only. Agent populates via "
            f"`SESSION_FINDINGS` blocks.\n\n"
        )
    with path.open("a") as f:
        f.write(f"\n## {date}\n")
        for b in bullets:
            f.write(f"- {b}\n")


def save_to_obsidian(template_or_title: str, session_id: str,
                     output: str) -> Path | None:
    """
    Save this session as a proper Obsidian note with frontmatter + tags +
    wikilinks. Also parse the SESSION_FINDINGS block and append specific
    findings into specialised log notes (Regime Log, Research Questions,
    Failed Archetypes, Macro Snapshots).

    Returns the path of the session note, or None if the vault doesn't exist.
    """
    if not OBSIDIAN_VAULT.exists():
        print(f"Obsidian vault not found at {OBSIDIAN_VAULT}. Skipping save.")
        return None

    now_ist = datetime.now(tz=IST)
    date = now_ist.strftime("%Y-%m-%d")
    time_str = now_ist.strftime("%H:%M")
    slug = _slugify(template_or_title)
    filename = f"{date} {slug}.md"
    path = OBSIDIAN_SESSIONS / filename

    # De-dupe: if same template ran twice today, suffix with session id tail
    if path.exists():
        tail = session_id.split("_")[-1][-6:] if "_" in session_id else session_id[-6:]
        filename = f"{date} {slug} {tail}.md"
        path = OBSIDIAN_SESSIONS / filename

    # Classify tags from the template name
    tag_map = {
        "goldm": "#instrument/goldm #archetype/supertrend",
        "crude": "#instrument/crude #archetype/supertrend",
        "nifty_sector": "#instrument/nifty-sectors #archetype/rotation",
        "pair_trading": "#archetype/pairs",
        "pcr_max_pain": "#instrument/nifty-options #archetype/options",
        "portfolio_correlation": "#archetype/portfolio-analysis",
        "event_day": "#event/session-plan",
        "hurst": "#archetype/regime-detection",
        "ml_regime": "#archetype/ml-regime",
        "new_strategy": "#archetype/new-design",
        "portfolio_review": "#archetype/portfolio-review",
    }
    matched_tags = next(
        (v for k, v in tag_map.items() if k in template_or_title.lower()),
        "#archetype/misc",
    )

    frontmatter = (
        f"---\n"
        f"date: {date}\n"
        f"time: {time_str}\n"
        f"template: {template_or_title}\n"
        f"session_id: {session_id}\n"
        f"agent_version: v3+\n"
        f"tags: [trade-manager, session, {slug}]\n"
        f"---\n\n"
    )
    header = (
        f"# {date} {template_or_title}\n\n"
        f"**Session:** `{session_id}` | **Tags:** {matched_tags}\n\n"
        f"Related: [[Trade Manager]] · [[Regime Log]] · [[Research Questions]]\n\n"
        f"---\n\n"
    )

    OBSIDIAN_SESSIONS.mkdir(parents=True, exist_ok=True)
    path.write_text(frontmatter + header + output)

    # Parse findings and fan out to log notes
    findings = _extract_findings(output)
    if findings:
        kind_groups: dict[str, list[str]] = {}
        for kind, body in findings:
            kind_groups.setdefault(kind, []).append(
                f"{body} ([[{path.stem}|session]])"
            )
        targets = {
            "REGIME_OBSERVATION": (OBSIDIAN_REGIME_LOG / "Regime Log.md", "Regime Log"),
            "MACRO_NOTE":         (OBSIDIAN_MACRO / "Macro Snapshots.md", "Macro Snapshots"),
            "RESEARCH_ANSWER":    (OBSIDIAN_QUESTIONS / "Research Answers.md", "Research Answers"),
            "OPEN_QUESTION":      (OBSIDIAN_QUESTIONS / "Open Questions.md", "Open Questions"),
            "FAILED_ARCHETYPE":   (OBSIDIAN_FAILED / "Failed Archetypes.md", "Failed Archetypes"),
            "NEW_METRIC":         (OBSIDIAN_VAULT / "Strategies" / "Metrics Log.md", "Strategy Metrics Log"),
        }
        for kind, bullets in kind_groups.items():
            target = targets.get(kind)
            if target:
                _append_to_log(target[0], target[1], bullets)

    print(f"Obsidian note saved: {path}")
    if findings:
        print(f"  {len(findings)} findings fanned out to log notes")
    return path


# ─── Session runner ────────────────────────────────────────────────────────

def run_session(client: Anthropic, config: dict, task: str, title: str,
                include_bootstrap: bool = True) -> tuple[str, str]:
    """Returns (output_text, session_id)."""
    env_id = config.get("environment_id", "env_01NU3zD4h5U6SkuhW3PeZDfi")
    vault_ids = [config["mcp_vault_id"]] if config.get("mcp_vault_id") else []

    create_kwargs = {
        "agent": config["agent_id"],
        "environment_id": env_id,
        "title": title,
    }
    if vault_ids:
        create_kwargs["vault_ids"] = vault_ids
    session = client.beta.sessions.create(**create_kwargs)
    print(f"Agent     : {config['agent_name']}")
    print(f"Session   : {session.id}")
    print(f"Env       : {env_id}")
    print(f"Bootstrap : {'ON (library + state injected)' if include_bootstrap else 'OFF'}")
    print("=" * 70)

    output_lines: list[str] = []
    full_message = build_task_message(task, include_bootstrap=include_bootstrap)

    # Open stream BEFORE send — prevents race condition on early events
    stream_dropped = False
    with client.beta.sessions.events.stream(session.id) as stream:
        client.beta.sessions.events.send(
            session.id,
            events=[{
                "type": "user.message",
                "content": [{"type": "text", "text": full_message}],
            }],
        )

        try:
            for event in stream:
                etype = event.type

                if etype == "agent.message":
                    for block in event.content:
                        text = getattr(block, "text", "")
                        if text:
                            print(text, end="", flush=True)
                            output_lines.append(text)

                elif etype == "agent.thinking":
                    print(".", end="", flush=True)

                elif etype == "agent.tool_use":
                    name = getattr(event, "name", "unknown")
                    print(f"\n[Tool: {name}]", flush=True)
                    output_lines.append(f"\n[Tool: {name}]")

                elif etype == "agent.tool_result":
                    is_error = getattr(event, "is_error", False)
                    content = getattr(event, "content", "")
                    preview = ""
                    if isinstance(content, list):
                        for block in content:
                            t = getattr(block, "text", None)
                            if t:
                                preview += t
                    elif isinstance(content, str):
                        preview = content
                    preview = preview[:500].replace("\n", " ")
                    tag = "Tool ERROR" if is_error else "Tool result"
                    print(f"\n[{tag}] {preview}", flush=True)
                    output_lines.append(f"\n[{tag}] {preview}")

                elif etype == "session.error":
                    err = getattr(event, "error", str(event))
                    print(f"\n[SESSION ERROR] {err}", flush=True)
                    output_lines.append(f"\n[SESSION ERROR] {err}")

                elif etype == "session.status_terminated":
                    print("\n--- Session terminated ---")
                    break

                elif etype == "session.status_idle":
                    stop_reason = getattr(event, "stop_reason", None)
                    stop_type = getattr(stop_reason, "type", None) if stop_reason else None
                    if stop_type == "requires_action":
                        # Agent wants permission to call a tool. This runner
                        # doesn't auto-approve; break out rather than hang.
                        # Fix: set mcp_toolset permission_policy to always_allow.
                        print(f"\n--- Session waiting on user approval (stop: requires_action) ---")
                        print("  This runner does not interactively approve tool calls.")
                        print("  Set mcp_toolset permission_policy to always_allow on the agent,")
                        print("  OR extend this runner to send session.action.allow events.")
                        break
                    print(f"\n--- Session idle (stop: {stop_type}) ---")
                    break

        except (httpx.RemoteProtocolError, httpx.ReadError,
                httpx.ConnectError, ConnectionError) as exc:
            # Long-running agent sessions (5–15 min) can have the TCP connection
            # dropped by an intermediate proxy. The partial output already collected
            # is still valuable — save it and warn the user.
            stream_dropped = True
            print(
                f"\n\n⚠  Stream disconnected mid-session ({type(exc).__name__}).\n"
                "   Partial output captured below. The agent session may still be\n"
                "   running server-side. Re-run the session to get the full response.\n",
                flush=True,
            )
            output_lines.append(f"\n[STREAM DROPPED: {type(exc).__name__}]")

    result = "\n".join(output_lines)
    if stream_dropped and output_lines:
        # Auto-save partial output so nothing is lost
        save_log(title + "_PARTIAL", result)
    return result, session.id


# ─── Interactive multi-turn ────────────────────────────────────────────────

def run_interactive(client: Anthropic, config: dict) -> None:
    env_id = config.get("environment_id", "env_01NU3zD4h5U6SkuhW3PeZDfi")
    now_ist = datetime.now(tz=IST)
    vault_ids = [config["mcp_vault_id"]] if config.get("mcp_vault_id") else []

    _kwargs = {
        "agent": config["agent_id"],
        "environment_id": env_id,
        "title": f"Interactive {now_ist.strftime('%Y-%m-%d %H:%M')}",
    }
    if vault_ids:
        _kwargs["vault_ids"] = vault_ids
    session = client.beta.sessions.create(**_kwargs)
    print(f"Interactive session: {session.id}")
    print("Empty line = send message. 'quit' = exit.")
    print("=" * 70)

    first_turn = True
    while True:
        lines: list[str] = []
        try:
            while True:
                line = input(">>> " if not lines else "... ")
                if line.lower().strip() == "quit":
                    print("Session ended.")
                    return
                if line == "" and lines:
                    break
                lines.append(line)
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            return

        task = "\n".join(lines)
        if not task.strip():
            continue

        message = build_task_message(task) if first_turn else task
        first_turn = False

        print()
        with client.beta.sessions.events.stream(session.id) as stream:
            client.beta.sessions.events.send(
                session.id,
                events=[{
                    "type": "user.message",
                    "content": [{"type": "text", "text": message}],
                }],
            )
            for event in stream:
                etype = event.type
                if etype == "agent.message":
                    for block in event.content:
                        text = getattr(block, "text", "")
                        if text:
                            print(text, end="", flush=True)
                elif etype == "session.status_idle":
                    stop = getattr(getattr(event, "stop_reason", None), "type", None)
                    if stop != "requires_action":
                        break
                elif etype == "session.status_terminated":
                    print("\n--- Session terminated ---")
                    return
        print("\n")


# ─── Entry point ───────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run a research task against the MCX/NSE Master Trade Manager."
    )
    group = ap.add_mutually_exclusive_group()
    group.add_argument("task_str", nargs="?", metavar="TASK", help="Task as a string")
    group.add_argument("--task", dest="task_file", metavar="FILE",
                       help="Path to a .txt file containing the task")
    group.add_argument("--template", choices=list(TASK_TEMPLATES),
                       help="Use a built-in task template")
    group.add_argument("--interactive", action="store_true",
                       help="Multi-turn interactive session")
    ap.add_argument("--list-templates", action="store_true",
                    help="Print available task templates and exit")
    ap.add_argument("--no-bootstrap", action="store_true",
                    help="Skip auto-injection of indian_markets_lib.py + "
                         "SESSION_STATE.md into the task message. Faster for "
                         "quick questions where the library isn't needed.")
    ap.add_argument("--no-obsidian", action="store_true",
                    help="Skip saving the session output to the Obsidian vault "
                         "at ~/Documents/Obsidian Vault/Trade Manager/")
    args = ap.parse_args()

    if args.list_templates:
        for name, body in TASK_TEMPLATES.items():
            print(f"\n[{name}]\n{body[:140]}...")
        return

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ERROR: Set ANTHROPIC_API_KEY before running.")

    config = load_config()
    client = Anthropic()

    bootstrap = not args.no_bootstrap
    save_obsidian = not args.no_obsidian

    def _finalize(title: str, output: str, sess_id: str) -> None:
        save_log(title, output)
        if save_obsidian:
            save_to_obsidian(title, sess_id, output)

    if args.interactive:
        run_interactive(client, config)
    elif args.template:
        task = TASK_TEMPLATES[args.template]
        output, sid = run_session(client, config, task, args.template,
                                  include_bootstrap=bootstrap)
        _finalize(args.template, output, sid)
    elif args.task_file:
        task = Path(args.task_file).read_text()
        title = Path(args.task_file).stem
        output, sid = run_session(client, config, task, title,
                                  include_bootstrap=bootstrap)
        _finalize(title, output, sid)
    elif args.task_str:
        output, sid = run_session(client, config, args.task_str, "manual",
                                  include_bootstrap=bootstrap)
        _finalize("manual", output, sid)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
