"""CLI entry point:  python -m demo [question] [options]

With no question it runs three scripted examples (RAG, parallel tool use, human-in-the-loop).
"""

from __future__ import annotations

try:  # optional: load .env if present
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

import argparse
import os
import sys

from . import runner
from .graph import build_graph, make_checkpointer
from .llm import PROVIDERS, get_llm

EXAMPLES = [
    ("How long do I have to get a refund on an annual plan?", None),
    ("How much more does the Business annual plan cost than the Pro annual plan?", None),
    ("What is 15% of the Pro annual plan price?", {"action": "approve"}),
]


def _print_result(res: dict) -> None:
    print(f"thread_id : {res['thread_id']}")
    print(f"route     : {res['route']}   iterations: {res['iterations']}   score: {res['score']}")
    print("trace:")
    for step in res["trace"]:
        print(f"  - {step}")
    if res["status"] == "awaiting_approval":
        print(f"status    : awaiting_approval\ndraft     : {res['draft']}")
    else:
        print(f"answer    : {res['answer']}")


def _human_decision(args, scripted: dict | None) -> dict:
    if scripted:
        print(f"[human] scripted decision: {scripted}")
        return scripted
    if args.auto_approve:
        return {"action": "approve"}
    if args.revise:
        return {"action": "revise", "feedback": args.revise}
    choice = input("Approve this draft? [y = approve / anything else = revision feedback]: ").strip()
    return {"action": "approve"} if choice.lower() in ("", "y", "yes") else {"action": "revise", "feedback": choice}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m demo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("question", nargs="?", help="question to ask (omit to run the scripted examples)")
    p.add_argument("--provider", choices=PROVIDERS, default=os.getenv("LLM_PROVIDER", "mock"))
    p.add_argument("--checkpointer", choices=("memory", "sqlite"), default=os.getenv("CHECKPOINTER", "memory"))
    p.add_argument("--thread-id", help="reuse a thread id (pairs well with --checkpointer sqlite)")
    p.add_argument("--max-iterations", type=int, default=3)
    p.add_argument("--approve", action="store_true", help="pause for human approval before finalizing")
    p.add_argument("--auto-approve", action="store_true", help="non-interactive: approve at the interrupt")
    p.add_argument("--revise", metavar="FEEDBACK", help="non-interactive: send this feedback at the interrupt once")
    p.add_argument("--mermaid", action="store_true", help="print the graph as a Mermaid diagram and exit")
    args = p.parse_args(argv)

    graph = build_graph(get_llm(args.provider), make_checkpointer(args.checkpointer))
    if args.mermaid:
        print(graph.get_graph().draw_mermaid())
        return 0

    jobs = [(args.question, None)] if args.question else EXAMPLES
    print(f"provider={args.provider} checkpointer={args.checkpointer}")
    for i, (question, scripted) in enumerate(jobs, 1):
        approve = args.approve or scripted is not None
        print(f"\n=== [{i}/{len(jobs)}] {question}" + ("  (human-in-the-loop)" if approve else ""))
        thread_id = args.thread_id or (None if args.question else f"example-{i}")
        res = runner.run(graph, question, thread_id=thread_id, require_approval=approve, max_iterations=args.max_iterations)
        rounds = 0
        while res["status"] == "awaiting_approval":
            print(f"[interrupt] paused at human_review (thread {res['thread_id']}, critic score {res['score']})")
            print(f"[interrupt] draft: {res['draft']}")
            decision = _human_decision(args, scripted)
            if args.revise and rounds >= 1:
                decision = {"action": "approve"}
            res = runner.resume(graph, res["thread_id"], **decision)
            rounds += 1
        _print_result(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
