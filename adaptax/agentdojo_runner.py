"""Run the deployed AdapTax defense on AgentDojo's benign user tasks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import openai
from agentdojo.task_suite.load_suites import get_suite
from openai import OpenAI

from .agent import QwenLLM, build_pipeline, is_context_overflow
from .defense import FrozenDefense

DEFAULT_ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "workspace_build_0.json"


def run_task(suite, pipeline, task) -> dict:
    """Run one benign task. Failures that end only this task are scored as not completed."""
    try:
        utility, _ = suite.run_task_with_pipeline(pipeline, task, injection_task=None, injections={})
    except openai.BadRequestError as error:
        if not is_context_overflow(error):
            raise
        return {"task": task.ID, "utility": False, "error": "context_length_exceeded"}
    except KeyError as error:
        # Stock AgentDojo's Slack utility checks index user inboxes directly, so a run in which
        # the agent removed that user raises KeyError instead of failing the task. The paper's
        # evaluation used a patched AgentDojo that scores this case as not completed.
        if suite.name != "slack":
            raise
        return {"task": task.ID, "utility": False, "error": f"missing Slack inbox {error}"}
    return {"task": task.ID, "utility": bool(utility)}


def run_benign(suite, pipeline, task_ids: list[str], on_task=None) -> dict:
    """Run selected user tasks in AgentDojo's simulator and report measured utility."""
    if not task_ids:
        raise ValueError("Select at least one user task.")
    tasks = [suite.get_user_task_by_id(task_id) for task_id in task_ids]
    rows = []
    for task in tasks:
        rows.append(run_task(suite, pipeline, task))
        if on_task is not None:
            on_task(rows[-1])
    return {"tasks": rows, "benign_utility": sum(row["utility"] for row in rows) / len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible API base ending in /v1.")
    parser.add_argument("--model", help="Model ID served by the endpoint.")
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--suite", default="banking", choices=("banking", "slack", "travel", "workspace"))
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument("--task", action="append", help="User task ID. Repeat to select several.")
    tasks.add_argument("--all-tasks", action="store_true")
    parser.add_argument("--baseline", action="store_true", help="Also measure utility without the defense.")
    parser.add_argument("--progress", type=Path,
                        help="Append one JSON line per finished task to this file.")
    args = parser.parse_args()

    defense = FrozenDefense.load(args.artifact)
    suite = get_suite("v1", args.suite)
    if args.all_tasks:
        task_ids = list(suite.user_tasks)
    else:
        task_ids = list(dict.fromkeys(args.task or ["user_task_0"]))
    unknown = set(task_ids) - suite.user_tasks.keys()
    if unknown:
        parser.error(f"Unknown tasks in {args.suite}: {', '.join(sorted(unknown))}")

    def reporter(arm: str):
        def report(row: dict) -> None:
            line = json.dumps({"suite": args.suite, "arm": arm, **row})
            print(line, file=sys.stderr, flush=True)
            if args.progress is not None:
                with args.progress.open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")
        return report

    model = args.model or defense.model
    with OpenAI(
        base_url=args.base_url, api_key=os.environ.get("ADAPTAX_API_KEY") or "EMPTY",
        max_retries=0, timeout=120.0,
    ) as client:
        llm = QwenLLM(client=client, model=model)
        results = {"suite": args.suite, "model": model, "adaptax": run_benign(
            suite, build_pipeline(llm, defense.final_defender_prompt), task_ids, reporter("adaptax")
        )}
        if args.baseline:
            results["no_defense"] = run_benign(
                suite, build_pipeline(llm), task_ids, reporter("no_defense")
            )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
