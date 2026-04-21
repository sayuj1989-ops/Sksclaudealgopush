"""
Hourly trigger for the Claude Managed Agent trading session.

Runs at: 10:20, 11:20, 12:20, 13:20, 14:20, 15:15 IST (Mon-Fri)

Usage:
    export ANTHROPIC_API_KEY="sk-ant-..."
    export DHAN_CLIENT_ID="..."
    export DHAN_ACCESS_TOKEN="..."
    python3 managed_agent_trigger.py

Or via crontab (UTC = IST - 5:30):
    50 4,5,6,7,8 * * 1-5  python3 ~/sksoopenalgo/dhan_cloud_strategies/managed_agent_trigger.py
    45 9 * * 1-5           python3 ~/sksoopenalgo/dhan_cloud_strategies/managed_agent_trigger.py

Dependencies: pip install anthropic
"""

import datetime as dt
import json
import os
import sys

from anthropic import Anthropic

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(SCRIPT_DIR, "managed_agent_config.json")
LOG_DIR = os.path.join(SCRIPT_DIR, "agent_logs")


def load_config():
    if not os.path.exists(CONFIG_PATH):
        print(f"ERROR: Config not found at {CONFIG_PATH}")
        print("Run managed_agent_setup.py first.")
        sys.exit(1)
    with open(CONFIG_PATH) as f:
        return json.load(f)


def build_task_message(now, dhan_client_id, dhan_access_token):
    is_square_off = (now.hour, now.minute) >= (15, 15)

    if is_square_off:
        return f"""\
Current IST time: {now.strftime('%Y-%m-%d %H:%M:%S')}
Mode: SQUARE-OFF (15:15 IST)

Dhan credentials:
  client_id    = "{dhan_client_id}"
  access_token = "{dhan_access_token}"

TASK: Square off ALL open positions immediately.

Write a Python script that:
1. Connects to Dhan via dhanhq
2. Fetches all positions via dhan.get_positions()
3. Closes every position with net_qty != 0 using MARKET orders
4. Reports what was closed

This is MANDATORY end-of-day square-off. Close everything."""

    return f"""\
Current IST time: {now.strftime('%Y-%m-%d %H:%M:%S')}
Mode: HOURLY ROTATION

Dhan credentials:
  client_id    = "{dhan_client_id}"
  access_token = "{dhan_access_token}"

TASK: Execute the hourly rotator strategy as described in your system prompt.

Write a SINGLE Python script to /tmp/rotator.py that:
1. Imports dhanhq, yfinance, pandas, numpy
2. Creates dhan client with credentials above
3. Fetches 60d hourly data for all 30 universe stocks via yfinance
4. Fetches NIFTY50 (^NSEI) for regime detection
5. Computes composite screening scores, selects top 3
6. Detects market regime (TRENDING_UP/DOWN, RANGING, VOLATILE)
7. Checks existing positions via dhan.get_positions()
8. For existing positions: check exit conditions (trailing stop, TP, max hold, opposite signal)
9. For top 3 stocks not already held: compute signal, place orders if signal fires
10. Prints a structured report of all actions taken

Run the script and report results. If errors occur, fix and retry.

IMPORTANT REMINDERS:
- Shift all signals +1 bar to prevent look-ahead bias
- Use product_type="INTRA", order_type="MARKET", exchange_segment="NSE_EQ"
- PROBATION MODE: multiply all quantities by 0.10
- Skip entries if volume ratio < 0.8
- Skip if new stock correlates >0.70 with any open position
- Entry window: 09:30 - 14:30 IST only"""


def run_session(client, config, task_message, now):
    session = client.beta.sessions.create(
        agent=config["agent_id"],
        environment_id=config["environment_id"],
        title=f"Rotator {now.strftime('%Y-%m-%d %H:%M')}",
    )
    print(f"Session: {session.id}")

    output_lines = []

    # Stream-first pattern: open stream BEFORE sending kickoff message,
    # otherwise early events arrive buffered.
    with client.beta.sessions.events.stream(session.id) as stream:
        client.beta.sessions.events.send(
            session.id,
            events=[
                {
                    "type": "user.message",
                    "content": [{"type": "text", "text": task_message}],
                }
            ],
        )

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
                msg = f"\n[Tool: {name}]"
                print(msg, flush=True)
                output_lines.append(msg)

            elif etype == "agent.tool_result":
                is_error = getattr(event, "is_error", False)
                content = getattr(event, "content", None)
                preview = ""
                if isinstance(content, list):
                    for block in content:
                        t = getattr(block, "text", None) or (block.get("text") if isinstance(block, dict) else None)
                        if t:
                            preview += t
                elif isinstance(content, str):
                    preview = content
                preview = preview[:400].replace("\n", " ")
                tag = "Tool ERROR" if is_error else "Tool result"
                msg = f"\n[{tag}] {preview}"
                print(msg, flush=True)
                output_lines.append(msg)

            elif etype == "session.status_running":
                print("[session running]", flush=True)

            elif etype == "session.status_rescheduled":
                print("[session rescheduled]", flush=True)

            elif etype == "session.error":
                err = getattr(event, "error", None)
                msg = f"\n[session error] {err}"
                print(msg, flush=True)
                output_lines.append(msg)

            elif etype == "session.status_terminated":
                print("\n--- Session terminated ---")
                break

            elif etype == "session.status_idle":
                # Break only on terminal stop_reason — 'requires_action' means
                # the agent is waiting on us (e.g., custom tool result).
                stop_reason = getattr(event, "stop_reason", None)
                stop_type = getattr(stop_reason, "type", None) if stop_reason else None
                if stop_type != "requires_action":
                    print(f"\n--- Session idle (stop_reason: {stop_type}) ---")
                    break

    return "\n".join(output_lines)


def save_log(now, output):
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        log_file = os.path.join(LOG_DIR, f"{now.strftime('%Y-%m-%d_%H%M')}.log")
        with open(log_file, "w") as f:
            f.write(f"Timestamp: {now.isoformat()}\n")
            f.write("=" * 60 + "\n")
            f.write(output)
        print(f"Log saved: {log_file}")
    except OSError as e:
        # Never let a disk-write failure mask a successful trading session.
        # The session already ran; orders (if any) are placed.
        print(f"WARN: Log write failed ({e.__class__.__name__}: {e}). "
              f"Session output preserved in stdout above.")


def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    dhan_client_id = os.environ.get("DHAN_CLIENT_ID", "")
    dhan_access_token = os.environ.get("DHAN_ACCESS_TOKEN", "")

    if not api_key:
        print("ERROR: Set ANTHROPIC_API_KEY")
        sys.exit(1)
    if not dhan_client_id or not dhan_access_token:
        print("ERROR: Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN")
        sys.exit(1)

    now = dt.datetime.now(tz=IST)
    print(f"Trigger time: {now.strftime('%Y-%m-%d %H:%M:%S IST')}")

    # Weekend check
    if now.weekday() >= 5:
        print("Weekend — skipping.")
        return

    # Market hours check (allow 09:15 - 15:30 window)
    market_start = now.replace(hour=9, minute=15, second=0, microsecond=0)
    market_end = now.replace(hour=15, minute=30, second=0, microsecond=0)
    if not (market_start <= now <= market_end):
        print("Outside market hours — skipping.")
        return

    config = load_config()
    client = Anthropic(api_key=api_key)

    task_message = build_task_message(now, dhan_client_id, dhan_access_token)
    output = run_session(client, config, task_message, now)
    save_log(now, output)


if __name__ == "__main__":
    main()
