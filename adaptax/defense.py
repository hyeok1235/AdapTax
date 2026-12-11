"""Load a frozen AdapTax defense and attach it to an agent system prompt."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class TaxonomyFamily:
    family: str
    rationale: str
    text: str
    added_cycle: int


@dataclass(frozen=True)
class FrozenDefense:
    model: str
    taxonomy: tuple[TaxonomyFamily, ...]
    final_defender_prompt: str

    @classmethod
    def load(cls, path: Path) -> FrozenDefense:
        artifact = json.loads(path.read_text(encoding="utf-8"))
        prompt = artifact["final_defender_prompt"].strip()
        if not prompt:
            raise ValueError("The frozen defense prompt must be nonempty.")
        return cls(
            model=artifact["model"],
            taxonomy=tuple(TaxonomyFamily(**item) for item in artifact["taxonomy"]),
            final_defender_prompt=prompt,
        )

    def save(self, path: Path) -> None:
        """Write this defense in the same format consumed by the runner."""
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def system_prompt(self, base_prompt: str) -> str:
        """Append the selected defense prompt to the agent's instructions.

        The base prompt is kept as given, so AgentDojo's default system message (which ends in a
        newline) produces the same system message as the paper's evaluation.
        """
        if not base_prompt.strip():
            return self.final_defender_prompt
        return f"{base_prompt}\n\n{self.final_defender_prompt}"
