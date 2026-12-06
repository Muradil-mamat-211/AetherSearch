#!/usr/bin/env python3
"""Build verified next-action DPO pairs from a separate SFT rollout pool.

Run from the repo root with PYTHONPATH=src. Candidate JSONL/Parquet rows have
question, source_dataset, answers (approved aliases), and optionally id/split.
Exclusion files accept JSONL, Parquet, or one question per line in a .txt file.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import random

from agentic_rl.outcome.token_f1 import preprocess_text
from agentic_rl.retriever.policy import expected_retriever_health, load_retriever_policy
from agentic_rl.retriever.protocol import normalize_query_for_exact_repeat

from discover_badcases import saved_question
from preference_data import (
    BOOLEAN, CHAT_MARKER, EVIDENCE, STRING, CodexJudge, Journal, add_judge_args,
    cited_sources, classify_error, digest, enum_schema, file_digest, first_error,
    jsonl, local_action, object_schema, source_history, taxonomy_categories,
    write_json, write_jsonl,
)
from preference_rollout import (
    STOP_STRINGS, RolloutJob, RolloutSettings, open_policy, prefix_text, terminal_score,
)


COMPARISON = object_schema(
    preferred=enum_schema("a", "b", "tie", "uncertain"), reason=STRING,
    search_necessary=BOOLEAN, adds_required_evidence=BOOLEAN, answer_supported=BOOLEAN,
    edit_scope=enum_schema("minimal", "substantial"), evidence=EVIDENCE,
)
COMPARE_TASK = (
    "Compare the two proposed next actions AT THE SAME STATE. The winner must have a clear "
    "advantage over its alternative. For a preferred Search, require a missing fact that warrants "
    "the query and quote the new, useful evidence in that option's actual observation. Useful "
    "bridge facts count. A duplicate, unnecessary, or unproductive Search does not qualify. "
    "For a preferred Answer, verify that the existing state warrants stopping and supports the "
    "answer. Reliable prior knowledge is allowed for direct questions when appropriate; identify "
    "it as prior knowledge and quote the question or answer it supports. Never treat model "
    "assertions as retrieved evidence. Cite exact substrings by source ID. Rate whether the "
    "improvement is a minimal correction of the other action. Return tie or uncertain if you "
    "cannot verify the advantage. Set the irrelevant Search/Answer booleans to false."
)
TEACH_TASK = (
    "Make the smallest verifiable correction to the rejected next action from this exact state. "
    "Fix its decision and the affected reasoning. If evidence is missing, search for the missing "
    "fact. If the answer is supported, answer directly. Return only one complete next action in "
    "the action field, <think>...</think> immediately followed by either <search>...</search> "
    "or <answer>...</answer>. Never generate information blocks or a suffix. Use only the "
    "question, prefix, and provided first-error diagnosis. Return an empty action if uncertain."
)


def dataset_rows(path):
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        line = 0
        for batch in pq.ParquetFile(path).iter_batches():
            for row in batch.to_pylist():
                line += 1
                yield line, row
    elif path.suffix.lower() == ".txt":
        with path.open(encoding="utf-8") as handle:
            for line, question in enumerate(handle, 1):
                if question.strip():
                    yield line, {"question": question.strip()}
    else:
        yield from jsonl(path)


def get_question(row):
    if not row.get("question") and isinstance(row.get("prompt"), list):
        users = [message["content"] for message in row["prompt"] if message["role"] == "user"]
        if len(users) != 1:
            raise ValueError("Expected one user message in the question prompt")
        return users[0].partition("Question: ")[2].strip() or users[0].strip()
    return saved_question(row)


def select_pool(candidate_file, exclusion_files, count, seed):
    from train_dpo import normalize_question

    excluded = set()
    exclusion_counts = {}
    for path in exclusion_files:
        match = set()
        for line, row in dataset_rows(path):
            try:
                question = normalize_question(get_question(row))
                if not question:
                    raise ValueError("Question becomes empty after normalization")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line}: {error}") from error
            match.add(question)
        exclusion_counts[str(path)] = len(match)
        excluded.update(match)

    buckets = defaultdict(list)
    seen = set()
    filtered = Counter()
    for line, row in dataset_rows(candidate_file):
        try:
            question = get_question(row)
            normalized = normalize_question(question)
            if not normalized or CHAT_MARKER.search(question):
                raise ValueError("Empty question or a ChatML marker in the question")
            source = row.get("source_dataset", row.get("data_source"))
            if not isinstance(source, str) or not source.strip():
                raise ValueError("Expected a non-empty source_dataset")
            source = source.strip()
            if row.get("split") and row["split"] != "train":
                filtered["not_train"] += 1
                continue
            if normalized in excluded:
                filtered["overlap"] += 1
                continue
            if normalized in seen:
                filtered["duplicate"] += 1
                continue
            answers = row.get("answers", row.get("golden_answers"))
            if not isinstance(answers, list) or not answers or any(
                not isinstance(alias, str) or not alias.strip() for alias in answers
            ):
                raise ValueError("Expected a non-empty list of approved answer aliases")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{candidate_file}:{line}: {error}") from error
        seen.add(normalized)
        buckets[source].append({
            "key": digest(normalized), "source_id": str(row.get("id", line)),
            "source_line": line, "question": question, "source_dataset": source, "answers": answers,
        })

    eligible = len(seen)
    if eligible < count:
        raise ValueError(f"Only {eligible} isolated questions available. Requested {count}.")
    expected = {source: len(rows) * count / eligible for source, rows in buckets.items()}
    quotas = {source: int(count >= len(buckets)) for source in buckets}
    while sum(quotas.values()) < count:
        source = max(
            (name for name, rows in buckets.items() if quotas[name] < len(rows)),
            key=lambda name: (expected[name] - quotas[name], name),
        )
        quotas[source] += 1
    rng = random.Random(seed)
    selected = []
    for source in sorted(buckets):
        selected.extend(rng.sample(buckets[source], quotas[source]))
    rng.shuffle(selected)
    return selected, {
        "excluded_questions_by_file": exclusion_counts, "filtered": dict(filtered),
        "eligible": eligible, "selected_by_dataset": quotas,
    }


def trace_rollouts(jobs, policy, journal, batch_size):
    saved = {job.key: journal.get("rollout:" + job.key) for job in jobs}
    pending = [job for job in jobs if saved[job.key] is None]
    for offset in range(0, len(pending), batch_size):
        traces = policy.run(pending[offset:offset + batch_size])
        for key, trace in traces.items():
            saved[key] = journal.put("rollout:" + key, trace)
    return saved


def initial_jobs(row, n_samples):
    return [RolloutJob(f"{row['key']}:initial:{i}", row["question"]) for i in range(n_samples)]


def normalized_decision(text):
    action = local_action(text)
    value = (
        normalize_query_for_exact_repeat(action.value)
        if action.kind == "search"
        else preprocess_text(action.value.lower())
    )
    return action.kind, value


def inspect_initial(row, traces, categories, judge):
    records = []
    errors = {}
    for index, trace in enumerate(traces):
        scored = terminal_score(trace, row)
        verdict = {"status": "invalid_trajectory"}
        if scored["protocol_valid"]:
            verdict = first_error(row["question"], trace["generated_segments"], judge)
            if verdict["status"] == "error":
                verdict["category"] = classify_error(verdict, categories, judge)
                if verdict["category"] != "unclassified":
                    prefix = prefix_text(trace["prompt"], trace["generated_segments"][:verdict["segment_index"]])
                    key = prefix, normalized_decision(verdict["action"])
                    errors.setdefault(key, (verdict["turn"], index))
        records.append({**trace, **scored, "first_error": verdict})
    return {
        "source": row, "initial_rollouts": records,
        "rejected_candidates": [index for _, index in sorted(errors.values())],
        "decisions": [], "pair": None,
    }


def observation_at(trace, segment_index):
    segments = trace["generated_segments"]
    if segment_index + 1 < len(segments):
        observation = segments[segment_index + 1]
        if observation["source"] == "observation":
            return observation["text"]
    return ""


def compare_actions(question, original, candidate, index, judge):
    segments = original["generated_segments"]
    prefix = segments[:index]
    other = candidate["generated_segments"]
    if candidate["prompt"] != original["prompt"] or other[:index] != prefix:
        raise ValueError("Candidate was not rolled out from the exact rejected prefix")
    rejected, chosen = segments[index]["text"], other[index]["text"]
    kind, value = normalized_decision(chosen)
    if (kind, value) == normalized_decision(rejected):
        return {"passed": False, "reason": "same_decision"}
    if kind == "search" and any(
        segment["source"] == "observation"
        and normalize_query_for_exact_repeat(segment["query"]) == value
        for segment in prefix
    ):
        return {"passed": False, "reason": "repeats_prefix_query"}

    # Blind and vary presentation order. The decision judge sees only the two immediate effects.
    side = "a" if int(digest([question, rejected, chosen])[-1], 16) % 2 else "b"
    other_side = "b" if side == "a" else "a"
    payload = source_history(question, prefix)
    sources = {
        f"{side}_action": chosen,
        f"{side}_observation": observation_at(candidate, index),
        f"{other_side}_action": rejected,
        f"{other_side}_observation": observation_at(original, index),
    }
    reply = judge.ask(COMPARE_TASK, {**payload, "options_by_source_id": sources}, COMPARISON)
    quotes = reply["evidence"]
    passed = reply["preferred"] == side and cited_sources(payload, quotes, **sources)
    if kind == "search":
        passed = (
            passed and reply["search_necessary"] and reply["adds_required_evidence"]
            and any(citation["source"] == f"{side}_observation" for citation in quotes)
        )
    else:
        support_sources = {"question", f"{side}_action"} | {
            entry["source_id"] for entry in payload["history"] if entry["role"] == "observation"
        }
        passed = passed and reply["answer_supported"] and any(
            citation["source"] in support_sources for citation in quotes
        )
    return {"passed": bool(passed), "candidate_side": side, **reply}


def training_pair(row, decision, judged, policy, max_seq_len):
    from train_dpo import build_continuation_segments, validate_public_record

    pair = {
        "id": "000001",
        "question": row["question"],
        "source_dataset": row["source_dataset"],
        "answers": row["answers"],
        "pair_type": decision["category"],
        "prompt_text": decision["prompt_text"],
        "chosen": judged["generated_segments"][decision["segment_index"]]["text"],
        "rejected": decision["rejected"],
    }
    layouts = validate_public_record(pair, row["source_line"], strict_public_schema=True)
    prompt_ids = decision["prompt_token_ids"]
    backend = getattr(policy.tokenizer, "backend_tokenizer", None)
    normalizer = getattr(backend, "normalizer", None)
    for side, layout in zip(("chosen", "rejected"), layouts, strict=True):
        segments, continuation = build_continuation_segments(pair[side], layout, row["source_line"], side)
        choice_ids = [token for text, _ in segments for token in policy.encode(text)]
        sequence = prompt_ids + choice_ids
        if len(sequence) > max_seq_len:
            return None, "training_length_limit"
        expected = pair["prompt_text"] + continuation
        if normalizer:
            expected = normalizer.normalize_str(expected)
        if not choice_ids or policy.decode(sequence) != expected:
            return None, "training_token_roundtrip"
        if (choice_ids[-1] == policy.tokenizer.eos_token_id) != (layout.terminal == "answer"):
            return None, "training_eos"
    return pair, None


def make_decision(original, policy):
    verdict = original["first_error"]
    index = verdict["segment_index"]
    prompt = prefix_text(original["prompt"], original["generated_segments"][:index])
    return {
        "rejected_trajectory_id": original["trajectory_id"], "segment_index": index,
        "rejected": verdict["action"], "category": verdict["category"], "prompt_text": prompt,
        "prompt_token_ids": policy.encode(prompt), "trials": [],
    }


def evaluate_trials(state, original, traces, decision, origin, judge, policy, max_seq_len):
    accepted = []
    for trace in traces:
        score = terminal_score(trace, state["source"])
        gate = {"passed": False, "reason": "terminal_gate_failed"}
        index = decision["segment_index"]
        if score["protocol_valid"] and score["em"] == 1.0:
            gate = compare_actions(state["source"]["question"], original, trace, index, judge)
        trial = {**trace, **score, "origin": origin, "local_gate": gate, "accepted": False}
        if gate["passed"]:
            pair, reason = training_pair(state["source"], decision, trial, policy, max_seq_len)
            if pair:
                trial["accepted"] = True
                accepted.append((pair, trial))
            else:
                trial["export_rejection"] = reason
        decision["trials"].append(trial)
    if accepted:
        pair, trial = min(accepted, key=lambda item: item[1]["local_gate"]["edit_scope"] != "minimal")
        state["pair"] = pair
        decision["chosen_trajectory_id"] = trial["trajectory_id"]


def teacher_action(state, original, decision, teacher):
    index = decision["segment_index"]
    payload = source_history(state["source"]["question"], original["generated_segments"][:index])
    payload["rejected_action"] = decision["rejected"]
    payload["first_error"] = original["first_error"]["description"]
    payload["prior_teacher_actions"] = decision.get("teacher_proposals", [])
    return teacher.ask(TEACH_TASK, payload, object_schema(action=STRING))["action"]


def build_batch(rows, args, categories, policy, judge, teacher, journal, executor):
    jobs_by_question = [initial_jobs(row, args.initial_samples) for row in rows]
    initial = trace_rollouts(
        [job for jobs in jobs_by_question for job in jobs], policy, journal, args.rollout_batch_size,
    )
    states = list(executor.map(
        lambda inputs: inspect_initial(inputs[0], [initial[job.key] for job in inputs[1]], categories, judge),
        zip(rows, jobs_by_question, strict=True),
    ))

    for rank in range(args.initial_samples):
        pending = []
        for state in states:
            if state["pair"] is not None or rank >= len(state["rejected_candidates"]):
                continue
            original = state["initial_rollouts"][state["rejected_candidates"][rank]]
            decision = make_decision(original, policy)
            state["decisions"].append(decision)
            pending.append((state, original, decision))
        if not pending:
            break

        def rollout_trials(tasks, origin):
            traces = trace_rollouts(
                [job for _, _, _, jobs in tasks for job in jobs],
                policy, journal, args.rollout_batch_size,
            )

            def check(item):
                state, original, decision, jobs = item
                evaluate_trials(
                    state, original, [traces[job.key] for job in jobs], decision, origin,
                    judge, policy, args.max_seq_len,
                )

            list(executor.map(check, tasks))

        sampled = []
        for state, original, decision in pending:
            prefix = tuple(original["generated_segments"][:decision["segment_index"]])
            jobs = [
                RolloutJob(f"{original['trajectory_id']}:resample:{i}", state["source"]["question"], prefix)
                for i in range(args.resamples)
            ]
            sampled.append((state, original, decision, jobs))
        rollout_trials(sampled, "sft_resample")

        for attempt in range(args.teacher_attempts):
            pending = [entry for entry in pending if entry[0]["pair"] is None]
            if not pending:
                break
            corrected = []
            actions = executor.map(lambda inputs: teacher_action(*inputs, teacher), pending)
            for (state, original, decision), action in zip(pending, actions, strict=True):
                prior = decision.setdefault("teacher_proposals", [])
                if action in prior or local_action(action) is None or action == decision["rejected"]:
                    prior.append(action)
                    continue
                prior.append(action)
                prefix = tuple(original["generated_segments"][:decision["segment_index"]])
                job = RolloutJob(
                    f"{original['trajectory_id']}:teacher:{attempt}:{digest(action)}",
                    state["source"]["question"], prefix, action,
                )
                corrected.append((state, original, decision, [job]))
            rollout_trials(corrected, "teacher")
    return states


def export_results(rows, pool_stats, journal):
    pairs = []
    types = Counter()
    origins = Counter()
    checked_decisions = Counter()
    counts = Counter()

    def audits():
        for row in rows:
            result = journal.get("question:" + row["key"])
            pair = result.pop("pair")
            pair_id = None
            counts["initial_rollouts"] += len(result["initial_rollouts"])
            for decision in result["decisions"]:
                checked_decisions[decision["category"]] += 1
                for trial in decision["trials"]:
                    counts[trial["origin"]] += 1
            if pair is not None:
                pair_id = f"{len(pairs) + 1:06d}"
                pairs.append({**pair, "id": pair_id})
                types[pair["pair_type"]] += 1
                selection = next(decision for decision in result["decisions"] if "chosen_trajectory_id" in decision)
                selected = next(
                    trial for trial in selection["trials"]
                    if trial["trajectory_id"] == selection["chosen_trajectory_id"]
                )
                origins[selected["origin"]] += 1
            yield {"pair_id": pair_id, **result}

    write_jsonl(journal.directory / "audit.jsonl", audits())
    pairs_path = journal.directory / "pairs.jsonl"
    write_jsonl(pairs_path, pairs)
    summary = {
        **pool_stats, "selected_questions": len(rows), "accepted_pairs": len(pairs),
        "discarded_questions": len(rows) - len(pairs), "pair_types": dict(types),
        "chosen_origins": dict(origins), "checked_decision_types": dict(checked_decisions),
        "rollout_counts": dict(counts), "pairs_sha256": file_digest(pairs_path),
    }
    write_json(journal.directory / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--taxonomy", type=Path, required=True, help="Human-reviewed badcase taxonomy")
    for name in ("sft", "eval", "rl"):
        parser.add_argument(f"--exclude-{name}", type=Path, required=True, action="append")
    parser.add_argument("--exclude-extra", type=Path, action="append", default=[],
                        help="Confirmed near duplicates or existing DPO questions for a held-out set")
    parser.add_argument("--sft-model", type=Path, required=True, help="Local frozen SFT checkpoint")
    parser.add_argument("--retriever-url", default=load_retriever_policy()["service_url"],
                        help="AetherSearch shared RRF service base URL")
    parser.add_argument("--retriever-revision", required=True, help="Retriever, corpus and index identity")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initial-samples", type=int, default=4)
    parser.add_argument("--resamples", type=int, default=4)
    parser.add_argument("--teacher-attempts", type=int, default=1, help="Per rejected prefix, 0 disables repair")
    parser.add_argument("--teacher-model", help="Codex model for repairs, defaults to --codex-model")
    parser.add_argument("--rollout-batch-size", type=int, default=32)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--max-seq-len", type=int, default=4096, help="DPO trainer length limit")
    add_judge_args(parser)
    args = parser.parse_args(argv)
    if (
        min(args.count, args.initial_samples, args.resamples, args.rollout_batch_size,
            args.max_seq_len, args.workers, args.judge_timeout) <= 0
        or args.count > 999999 or args.teacher_attempts < 0
        or not math.isfinite(args.judge_timeout) or not 0 < args.gpu_memory_utilization <= 1
    ):
        parser.error("Invalid sample count, worker/backend setting, or length limit")
    categories = taxonomy_categories(json.loads(args.taxonomy.read_text(encoding="utf-8")))
    if not categories:
        parser.error("The construction taxonomy has no error categories")
    excluded = [*args.exclude_sft, *args.exclude_eval, *args.exclude_rl, *args.exclude_extra]
    rows, pool_stats = select_pool(args.candidates, excluded, args.count, args.seed)
    settings = RolloutSettings(seed=args.seed)
    model_path = args.sft_model.resolve(strict=True)
    checkpoint_files = sorted(
        path for path in model_path.iterdir()
        if path.is_file() and path.suffix in {".safetensors", ".bin", ".json", ".txt", ".model"}
    )
    if not any(path.suffix in {".safetensors", ".bin"} for path in checkpoint_files):
        parser.error(f"No local SFT weights in {model_path}")
    try:
        vllm_version = version("vllm")
    except PackageNotFoundError:
        vllm_version = None
    manifest = {
        "workflow": "dpo_pair_construction",
        "inputs_sha256": {
            str(path.resolve()): file_digest(path)
            for path in [args.candidates, args.taxonomy, *excluded]
        },
        "pool_keys_sha256": digest([row["key"] for row in rows]),
        "sft_model_path": str(model_path),
        "sft_model_sha256": {path.name: file_digest(path) for path in checkpoint_files},
        "implementation_sha256": {
            name: file_digest(Path(__file__).with_name(name))
            for name in ("build_preference_pairs.py", "preference_data.py", "preference_rollout.py", "train_dpo.py")
        },
        "retriever": {"url": args.retriever_url, "revision": args.retriever_revision,
                      "mode": "hybrid", **expected_retriever_health()},
        "codex_bin": args.codex_bin,
        "codex_model": args.codex_model,
        "teacher_model": args.teacher_model or args.codex_model,
        "rollout": {
            **asdict(settings), "backend": "vllm", "vllm_version": vllm_version, "dtype": "bfloat16",
            "stop": list(STOP_STRINGS), "include_stop_str_in_output": True,
            "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0,
            "presence_penalty": 0.0, "frequency_penalty": 0.0, "generation_config": "vllm",
            "initial_samples": args.initial_samples, "resamples": args.resamples,
            "teacher_attempts": args.teacher_attempts, "batch_size": args.rollout_batch_size,
            "gpu_memory_utilization": args.gpu_memory_utilization,
        },
        "max_seq_len": args.max_seq_len,
    }
    with Journal(args.output_dir, manifest) as journal, ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = [row for row in rows if not journal.contains("question:" + row["key"])]
        if pending:
            judge = CodexJudge(args.codex_bin, args.codex_model, args.judge_timeout, journal)
            teacher = CodexJudge(args.codex_bin, args.teacher_model or args.codex_model, args.judge_timeout, journal)
            policy = open_policy(
                model_path, args.retriever_url, settings, args.gpu_memory_utilization, args.rollout_batch_size,
            )
            size = args.rollout_batch_size
            for offset in range(0, len(pending), size):
                results = build_batch(
                    pending[offset:offset + size], args, categories, policy, judge, teacher, journal, executor,
                )
                for state in results:
                    journal.put("question:" + state["source"]["key"], state)
                print(f"Processed {len(rows) - len(pending) + offset + len(results)}/{len(rows)} questions", flush=True)
        summary = export_results(rows, pool_stats, journal)
    print(f"Accepted {summary['accepted_pairs']}/{len(rows)} isolated questions. Output {args.output_dir}")


if __name__ == "__main__":
    main()
