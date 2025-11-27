

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from agent.graph_hybrid import run_agent


def _run_single(question: str, format_hint: str, thread_id: Optional[str] = None) -> Dict:
    state = run_agent(question, format_hint, thread_id=thread_id)
    return {
        "final_answer": state.get("final_answer", ""),
        "sql": state.get("executed_sql", "") or "",
        "confidence": state.get("confidence", 0.5),
        "explanation": state.get("explanation", ""),
        "citations": state.get("citations", []),
    }


def _load_jsonl(path: Path) -> List[Dict]:
    entries: List[Dict] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        entries.append(json.loads(line))
    return entries


def _write_jsonl(path: Path, rows: List[Dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            json.dump(row, stream)
            stream.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Retail Analytics hybrid agent.")
    parser.add_argument("--question", type=str, help="Single question to answer.")
    parser.add_argument("--format-hint", type=str, default="", help="Format hint for single question.")
    parser.add_argument("--batch", type=str, help="Path to JSONL file with id/question/format_hint.")
    parser.add_argument("--out", type=str, default="outputs_hybrid.jsonl", help="Output JSONL path for batch mode.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.question and not args.batch:
        print("Provide --question for single run or --batch for evaluation.", file=sys.stderr)
        return 1

    if args.question:
        payload = _run_single(args.question, args.format_hint)
        print(json.dumps(payload, indent=2))
        return 0

    batch_path = Path(args.batch)
    entries = _load_jsonl(batch_path)
    outputs: List[Dict] = []
    for item in entries:
        question = item["question"]
        format_hint = item.get("format_hint", "")
        identifier = item.get("id") or str(uuid.uuid4())
        result = _run_single(question, format_hint, thread_id=identifier)
        outputs.append(
            {
                "id": identifier,
                **result,
            }
        )
        print(f"Answered {identifier}", file=sys.stderr)

    out_path = Path(args.out)
    _write_jsonl(out_path, outputs)
    print(f"Wrote {len(outputs)} answers to {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

