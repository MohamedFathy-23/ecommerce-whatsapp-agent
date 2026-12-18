"""Interactive terminal simulator: same agent + same tools as the WhatsApp bot.

Usage:
    python simulate_chat.py                    # customer id "sim_customer_1"
    python simulate_chat.py --customer 2010001 # choose the simulated WhatsApp ID
    python simulate_chat.py --trace            # also print every tool call

In-chat commands:  /switch <id>  /reset  /trace  /exit
"""
from __future__ import annotations

import argparse
import logging

from agent import get_agent, reset_session


def _print_trace(trace: list[dict]) -> None:
    for step in trace:
        status = "ok" if step["success"] else f"FAILED ({step['error_code']})"
        print(f"   [tool] {step['tool']}({step['args']}) -> {status}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Terminal simulator for the WhatsApp store agent")
    parser.add_argument("--customer", default="sim_customer_1", help="simulated WhatsApp ID")
    parser.add_argument("--trace", action="store_true", help="print tool calls")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    agent = get_agent()
    customer = args.customer
    show_trace = args.trace

    print(f"Simulator ready. You are customer '{customer}'. Commands: /switch <id>, /reset, /trace, /exit")
    while True:
        try:
            text = input(f"\nYou ({customer}): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return
        if not text:
            continue
        if text in ("/exit", "/quit"):
            print("Bye.")
            return
        if text.startswith("/switch"):
            parts = text.split(maxsplit=1)
            if len(parts) == 2 and parts[1].strip():
                customer = parts[1].strip()
                print(f"Switched to customer '{customer}' (separate chat + cart).")
            else:
                print("Usage: /switch <customer_id>")
            continue
        if text == "/reset":
            reset_session(customer)
            print("Conversation history cleared (the cart in the database is kept).")
            continue
        if text == "/trace":
            show_trace = not show_trace
            print(f"Tool trace {'on' if show_trace else 'off'}.")
            continue

        result = agent.chat(customer, text)
        if show_trace:
            _print_trace(result.tool_calls)
        print(f"\nAgent: {result.reply}")


if __name__ == "__main__":
    main()
