#!/usr/bin/env python3
"""Find the first error per saved SFT rollout and count recurring failure types.

Run from the repo root with PYTHONPATH=src. Input is eval's rollouts.jsonl.
Review taxonomy_proposed.json before passing the taxonomy to the pair builder.
Pass --taxonomy to reclassify the saved first-error judgments after review.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import json
import math
from pathlib import Path

from preference_data import (
    CodexJudge,
    Journal,
    TAXONOMY,
    add_judge_args,
    classify_error,
    file_digest,
    first_error,
    jsonl,
    taxonomy_categories,
    write_json,
    write_jsonl,
)


def saved_question(record):
    question = record.get("question")
    if isinstance(question, str) and question.strip():
        return question.strip()
    _, marker, user_turn = record.get("prompt", "").partition("<|im_start|>user\n")
    _, label, question = user_turn.partition("<|im_end|>")[0].partition("Question: ")
    if not marker or not label or not question.strip():
        raise ValueError("Saved row requires a question or an AetherSearch ChatML prompt")
    return question.strip()


def inspect_rollouts(rollout_file, max_rollouts, judge, journal, workers):
    def inspect(item):
        line, row = item
        key = f"review:{line}"
        record = journal.get(key)
        if record is not None:
            return record
        try:
            question = saved_question(row)
            segments = row["generated_segments"]
            if not isinstance(segments, list) or any(
                item["source"] not in {"model", "observation"} or not isinstance(item["text"], str)
                for item in segments
            ):
                raise ValueError("Expected segmented model actions and observations")
            reference = {
                "question_id": row["question_id"],
                "rollout_idx": row["rollout_idx"],
                "dataset": row["dataset"],
                "source_line": line,
            }
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{rollout_file}:{line}: {error}") from error
        return journal.put(key, {**reference, "question": question, **first_error(question, segments, judge)})

    # Keep the number of in-memory rollout rows bounded while parallelizing across traces.
    records = []
    source = islice(jsonl(rollout_file), max_rollouts)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        while batch := list(islice(source, 8 * workers)):
            records.extend(executor.map(inspect, batch))
            print(f"Reviewed {len(records)} rollouts", flush=True)
    if not records:
        raise ValueError(f"No rollout records found in {rollout_file}")
    return records


def propose_taxonomy(records, judge):
    errors = Counter(row["description"] for row in records if row["status"] == "error")
    descriptions = [{"description": key, "count": count} for key, count in errors.most_common()]
    task = (
        "Group recurring actionable next-decision errors into a compact, non-overlapping "
        "taxonomy. Give each category a snake_case ID, an inclusion definition, and an exclusions "
        "definition that resolves boundaries with other categories. Include malformed protocol if "
        "present. Keep distinct failure mechanisms distinct. Do not estimate frequencies."
    )
    if not descriptions:
        return {"categories": []}
    proposals = []
    for offset in range(0, len(descriptions), 120):
        proposal = judge.ask(task, {"observed_errors": descriptions[offset:offset + 120]}, TAXONOMY)
        proposals.extend(taxonomy_categories(proposal))
    if len(descriptions) <= 120:
        return {"categories": proposals}
    final = judge.ask(
        task + " Merge equivalent categories from the batches into a single taxonomy.",
        {"batch_categories": proposals}, TAXONOMY,
    )
    taxonomy_categories(final)
    return final


def classify_records(records, categories, judge, workers):
    def classify(row):
        if row["status"] != "error":
            return row
        return {**row, "category": classify_error(row, categories, judge)}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(classify, records))


def summarize(records, categories, taxonomy_source, rollout_file):
    statuses = Counter(row["status"] for row in records)
    cases = defaultdict(list)
    for row in records:
        if row["status"] == "error":
            cases[row["category"]].append(row)
    types = []
    for category in [*categories, {"id": "unclassified", "description": "Needs taxonomy review"}]:
        entries = cases[category["id"]]
        types.append({
            **category,
            "count": len(entries),
            "share_of_rollouts": len(entries) / len(records),
            "share_of_confirmed_errors": len(entries) / statuses["error"] if statuses["error"] else None,
            "examples": [{
                key: row[key]
                for key in ("question_id", "rollout_idx", "source_line", "turn", "action")
            } for row in entries[:3]],
        })
    return {
        "rollout_file": str(rollout_file),
        "taxonomy_source": taxonomy_source,
        "n_rollouts": len(records),
        "statuses": dict(statuses),
        "categories": types,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, help="Human-reviewed taxonomy JSON")
    parser.add_argument("--max-rollouts", type=int, help="Inspect only the first N rows in a pilot")
    add_judge_args(parser)
    args = parser.parse_args(argv)
    if not math.isfinite(args.judge_timeout) or min(args.workers, args.judge_timeout) <= 0 or (
        args.max_rollouts is not None and args.max_rollouts < 1
    ):
        parser.error("Worker count, timeout and pilot size must be positive")
    manifest = {
        "workflow": "badcase_discovery",
        "rollouts": str(args.rollout_file.resolve()),
        "rollouts_sha256": file_digest(args.rollout_file),
        "max_rollouts": args.max_rollouts,
        "codex_bin": args.codex_bin,
        "codex_model": args.codex_model,
        "implementation_sha256": {
            name: file_digest(Path(__file__).with_name(name))
            for name in ("discover_badcases.py", "preference_data.py")
        },
    }
    taxonomy = json.loads(args.taxonomy.read_text(encoding="utf-8")) if args.taxonomy else None
    with Journal(args.output_dir, manifest) as journal:
        judge = CodexJudge(args.codex_bin, args.codex_model, args.judge_timeout, journal)
        records = inspect_rollouts(args.rollout_file, args.max_rollouts, judge, journal, args.workers)
        if taxonomy is None:
            taxonomy = propose_taxonomy(records, judge)
            write_json(args.output_dir / "taxonomy_proposed.json", taxonomy)
        categories = taxonomy_categories(taxonomy)
        records = classify_records(records, categories, judge, args.workers)
        summary = summarize(
            records, categories, str(args.taxonomy) if args.taxonomy else "proposed",
            args.rollout_file.resolve(),
        )
        write_jsonl(args.output_dir / "first_errors.jsonl", records)
        write_json(args.output_dir / "summary.json", summary)
    print("| Category | Count | Share of rollouts | Share of confirmed errors |")
    print("|---|---:|---:|---:|")
    for entry in summary["categories"]:
        share = entry["share_of_confirmed_errors"]
        relative = f"{share:.2%}" if share is not None else "—"
        print(f"| {entry['id']} | {entry['count']} | {entry['share_of_rollouts']:.2%} | {relative} |")
    print(f"Rollout counts {summary['statuses']}")


if __name__ == "__main__":
    main()
