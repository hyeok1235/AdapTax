"""Generate new defense prompt candidates from the released taxonomy."""

import argparse
import os
from dataclasses import replace
from pathlib import Path

from openai import OpenAI

from adaptax.defense import FrozenDefense
from adaptax.synthesis import build_render_prompt, synthesize_candidates

DEFAULT_ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "workspace_build_0.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model")
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("build/candidates"))
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")

    defense = FrozenDefense.load(args.artifact)
    model = args.model or defense.model
    with OpenAI(
        base_url=args.base_url, api_key=os.environ.get("ADAPTAX_API_KEY") or "EMPTY",
        max_retries=0, timeout=120.0,
    ) as client:
        prompts = synthesize_candidates(client, model, build_render_prompt(defense.taxonomy), args.count)

    args.out.mkdir(parents=True)
    for index, prompt in enumerate(prompts, start=1):
        replace(defense, model=model, final_defender_prompt=prompt).save(
            args.out / f"candidate_{index}.json"
        )


if __name__ == "__main__":
    main()
