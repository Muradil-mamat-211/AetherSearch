"""CPU checks for the two-stage diagnosis and DPO construction workflow."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agentic_rl.retriever.client import HybridRetrieverClient
from agentic_rl.retriever.policy import expected_retriever_health, load_retriever_policy
from agentic_rl.retriever.protocol import RetrievalDocument, RetrievalResponse

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "dpo/scripts"
sys.path.insert(0, str(SCRIPT_DIR))

import build_preference_pairs as builder
import discover_badcases as discovery
from preference_data import CodexJudge, Journal, STATE_TASK, VERDICT_TASK, digest, jsonl
from preference_rollout import (
    FrozenPolicy, GeneratedAction, RolloutJob, open_policy, public_prefix, request_seed,
)
from train_dpo import AetherSearchDPODataset, normalize_question


PARIS_QUESTION = "Which city is the capital of France?"
HOLMES_QUESTION = "Which writer created the detective Sherlock Holmes?"
TAXONOMY = {"categories": [
    {"id": "redundant_search", "description": "Repeats a resolved search", "excludes": "New information need"},
    {"id": "premature_answer", "description": "Answers without reliable support", "excludes": "Justified prior knowledge"},
]}


def action(kind, value, think="Consider the evidence."):
    return f"<think>{think}</think><{kind}>{value}</{kind}>"


class CharacterTokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [
            index
            for position, part in enumerate(text.split("<|im_end|>"))
            for index in ([0] if position else []) + [ord(char) for char in part]
        ]

    def decode(self, ids, **kwargs):
        return "".join("<|im_end|>" if index == 0 else chr(index) for index in ids)

    def __call__(self, text, **kwargs):
        ids = [self.encode(item) for item in text] if isinstance(text, list) else self.encode(text)
        return SimpleNamespace(input_ids=ids)


class FakeRetriever:
    facts = {
        "France capital": ("france", "Paris is the capital of France."),
        "Edinburgh population": ("edinburgh", "Edinburgh has about 500,000 residents."),
        "Sherlock Holmes creator": ("holmes", "Arthur Conan Doyle created Sherlock Holmes."),
    }

    def __init__(self):
        self.queries = []

    def retrieve(self, queries, *, top_k):
        assert top_k == 3
        self.queries.extend(queries)
        return RetrievalResponse(tuple(
            (RetrievalDocument(*self.facts[query]),) for query in queries
        ))


class FakeJudge:
    def __init__(self, *args):
        self.calls = []

    def ask(self, task, payload, schema):
        self.calls.append((task, payload))
        assert not {"answers", "ground_truth", "em", "f1", "origin"} & payload.keys()
        if task == STATE_TASK:
            assert set(payload) == {"question", "history"}
            return {
                "question_goal": payload["question"], "known_evidence": [], "missing_facts": [],
                "can_answer": "uncertain", "evidence": [],
            }
        if task == VERDICT_TASK:
            text = payload["action"]
            repeat = "<search>France capital</search>" in text and len(payload["history"]) == 2
            wrong = "<answer>Agatha Christie</answer>" in text
            return {
                "verdict": "error" if repeat or wrong else "acceptable",
                "description": "Redundant search" if repeat else "Premature answer" if wrong else "Acceptable",
                "evidence": [{"source": "action", "quote": text}] if repeat or wrong else [],
            }
        if task.startswith("Group recurring"):
            return TAXONOMY
        if task.startswith("Assign the observed"):
            return {"category": "redundant_search" if "Redundant" in payload["error_description"] else "premature_answer"}
        if task == builder.TEACH_TASK:
            assert payload["question"] == HOLMES_QUESTION and not payload["history"]
            assert "Agatha Christie" in payload["rejected_action"]
            return {"action": action("search", "Sherlock Holmes creator")}
        if task == builder.COMPARE_TASK:
            assert set(payload) == {"question", "history", "options_by_source_id"}
            sources = payload["options_by_source_id"]
            for side in ("a", "b"):
                if "<answer>Paris</answer>" in sources[f"{side}_action"]:
                    return {
                        "preferred": side, "reason": "Answer follows from existing evidence.",
                        "search_necessary": False, "adds_required_evidence": False,
                        "answer_supported": True, "edit_scope": "minimal",
                        "evidence": [{"source": "history:1", "quote": "Paris is the capital of France."}],
                    }
                if "Arthur Conan Doyle" in sources[f"{side}_observation"]:
                    return {
                        "preferred": side, "reason": "Search establishes the writer.",
                        "search_necessary": True, "adds_required_evidence": True,
                        "answer_supported": False, "edit_scope": "minimal",
                        "evidence": [{"source": f"{side}_observation", "quote": "Arthur Conan Doyle created Sherlock Holmes."}],
                    }
            # A terminal-correct trajectory with irrelevant retrieval still fails.
            return {
                "preferred": "tie", "reason": "The new observation does not establish the writer.",
                "search_necessary": False, "adds_required_evidence": False,
                "answer_supported": False, "edit_scope": "substantial", "evidence": [],
            }
        raise AssertionError(task)


def fake_policy(settings, retriever):
    tokenizer = CharacterTokenizer()
    calls = []
    initial_holmes = {
        request_seed(settings.seed, f"{digest(normalize_question(HOLMES_QUESTION))}:initial:{i}", 0)
        for i in range(4)
    }
    first_paris = f"{digest(normalize_question(PARIS_QUESTION))}:initial:0"
    paris_wrong_branch = request_seed(settings.seed, f"{first_paris}:resample:0", 1)

    def generate(requests):
        calls.extend(requests)
        for request in requests:
            prompt = tokenizer.decode(request.prompt_ids)
            observations = prompt.split("<|im_start|>assistant\n")[1].count("</information>")
            if PARIS_QUESTION in prompt:
                if observations == 0:
                    text = action("search", "France capital")
                elif request.seed == paris_wrong_branch:
                    text = action("answer", "Berlin")
                elif observations == 2 or request.seed in {
                    request_seed(settings.seed, f"{first_paris}:resample:{i}", 1) for i in range(1, 4)
                }:
                    text = action("answer", "Paris")
                else:
                    text = action("search", "France capital")
            elif request.seed in initial_holmes:
                text = action("answer", "Agatha Christie")
            elif observations:
                text = action("answer", "Arthur Conan Doyle")
            else:
                text = action("search", "Edinburgh population")
            yield GeneratedAction(text, tokenizer.encode(text), "stop")

    return FrozenPolicy(tokenizer, generate, retriever, settings), calls


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


class DpoDataConstructionTest(unittest.TestCase):
    def test_search_observation_preserves_shared_retrieval_scores(self):
        tokenizer = CharacterTokenizer()
        settings = builder.RolloutSettings()
        url = load_retriever_policy()["service_url"]
        client = HybridRetrieverClient(url, timeout_seconds=180, default_top_k=settings.top_k_retrieval)
        actions = iter([action("search", "France capital"), action("answer", "Paris")])

        def generate(requests):
            for _ in requests:
                text = next(actions)
                yield GeneratedAction(text, tokenizer.encode(text), "stop")

        scores = [2 / 61, 1 / 62, 1 / 63]
        hits = [
            {"document": {"id": str(number), "contents": f"Wiki-18 passage {number}."}, "score": score}
            for number, score in enumerate(scores, start=1)
        ]
        body = io.BytesIO(json.dumps({"result": [hits]}).encode())
        with patch("agentic_rl.retriever.client.urllib.request.urlopen", return_value=body) as post:
            policy = FrozenPolicy(tokenizer, generate, client, settings)
            trace = policy.run([RolloutJob("paris", PARIS_QUESTION)])["paris"]

        request = post.call_args.args[0]
        self.assertEqual(request.full_url, url + "/retrieve")
        self.assertEqual(json.loads(request.data), {
            "queries": ["France capital"], "topk": 3, "mode": "hybrid", "return_scores": True,
        })
        observation = trace["generated_segments"][1]
        self.assertEqual([document["score"] for document in observation["documents"]], scores)

    def test_dpo_rejects_incompatible_live_retrieval_settings(self):
        health = {
            **expected_retriever_health(), "ready": True,
            "faiss_gpu_enabled": True, "index_type": "GpuIndexFlatIP",
            "encoder_dtype": "float16", "faiss_gpu_use_fp16": True,
            "corpus_passages": 3, "index_ntotal": 3, "embedding_dimension": 768,
        }
        for key, value in (("rrf_k", 40), ("faiss_gpu_use_fp16", False)):
            with self.subTest(key=key):
                body = io.BytesIO(json.dumps({**health, key: value}).encode())
                with patch("agentic_rl.retriever.health.urllib.request.urlopen", return_value=body):
                    with self.assertRaisesRegex(RuntimeError, key):
                        open_policy("mock-model", "http://mock", builder.RolloutSettings(), 0.5, 1)

    def test_codex_exec_structured_reply_and_resume_cache(self):
        def run(command, **kwargs):
            self.assertEqual(command[1], "exec")
            self.assertEqual(command[command.index("--sandbox") + 1], "read-only")
            self.assertIn("--ephemeral", command)
            self.assertIn("--ignore-user-config", command)
            self.assertEqual(command[-1], "-")
            schema_path = Path(command[command.index("--output-schema") + 1])
            self.assertEqual(json.loads(schema_path.read_text())["required"], ["category"])
            self.assertIn('"question":"mock question"', kwargs["input"])
            reply_path = Path(command[command.index("--output-last-message") + 1])
            reply_path.write_text('{"category":"premature_answer"}', encoding="utf-8")
            event = {"type": "item.completed", "item": {"type": "agent_message"}}
            return SimpleNamespace(returncode=0, stdout=json.dumps(event), stderr="")

        with tempfile.TemporaryDirectory() as temporary, Journal(Path(temporary), {"mock": True}) as journal:
            with patch("preference_data.shutil.which", return_value="/mock/codex"), patch(
                "preference_data.subprocess.run", side_effect=run,
            ) as executed:
                judge = CodexJudge("codex", "fixture-model", 30, journal)
                expected = {"category": "premature_answer"}
                for _ in range(2):
                    response = judge.ask(
                        "classify", {"question": "mock question"}, builder.object_schema(category=builder.STRING),
                    )
                    self.assertEqual(response, expected)
                executed.assert_called_once()

    def test_discovery_reveals_one_action_at_a_time(self):
        search = action("search", "France capital")
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            rollouts = write_rows(root / "rollouts.jsonl", [{
                "question_id": "q", "dataset": "nq", "rollout_idx": 0,
                "prompt": public_prefix(PARIS_QUESTION),
                "ground_truth": ["GOLD_DO_NOT_SEND"], "em": 1,
                "generated_segments": [
                    {"source": "model", "text": search},
                    {"source": "observation", "text": "<information>Paris is the capital of France.</information>"},
                    {"source": "model", "text": search},
                    {"source": "observation", "text": "<information>UNSEEN_RESULT</information>"},
                    {"source": "model", "text": action("answer", "UNSEEN_SUFFIX")},
                ],
            }])
            judge = FakeJudge()
            run_dir = root / "run"
            with patch.object(discovery, "CodexJudge", return_value=judge):
                args = ["--rollout-file", str(rollouts), "--output-dir", str(run_dir)]
                discovery.main(args)
            report = [row for _, row in jsonl(run_dir / "first_errors.jsonl")][0]
            self.assertEqual((report["source_line"], report["turn"], report["action"]), (1, 2, search))
            summary = json.loads((run_dir / "summary.json").read_text())
            self.assertEqual(summary["categories"][0]["share_of_rollouts"], 1)
            self.assertEqual([task for task, _ in judge.calls[:4]], [STATE_TASK, VERDICT_TASK] * 2)
            self.assertNotIn("UNSEEN", str(judge.calls))
            self.assertNotIn("GOLD_DO_NOT_SEND", str(judge.calls))

    def test_builder_runs_both_gates_and_repairs_search_with_fresh_retrieval(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            candidates = write_rows(root / "candidates.jsonl", [
                {"id": "from_sft", "question": " Seen During SFT？ ", "source_dataset": "nq", "answers": ["X"]},
                {"id": "from_eval", "question": "Seen during eval?", "source_dataset": "nq", "answers": ["X"]},
                {"id": "from_rl", "question": "Seen during RL?", "source_dataset": "nq", "answers": ["X"]},
                {"id": "near_dup", "question": "Reviewed near duplicate?", "source_dataset": "nq", "answers": ["X"]},
                {"id": "paris", "question": PARIS_QUESTION, "source_dataset": "nq", "answers": ["Paris"]},
                {"id": "holmes", "question": HOLMES_QUESTION, "source_dataset": "triviaqa", "answers": ["Arthur Conan Doyle"]},
            ])
            exclusions = {}
            for name, question in {
                "sft": "seen during sft", "eval": "Seen during eval?", "rl": "Seen during RL?",
                "extra": "Reviewed near duplicate?",
            }.items():
                exclusions[name] = root / f"{name}.txt"
                exclusions[name].write_text(question + "\n", encoding="utf-8")
            taxonomy = root / "taxonomy.json"
            taxonomy.write_text(json.dumps(TAXONOMY), encoding="utf-8")
            model = root / "model"
            model.mkdir()
            (model / "model.safetensors").write_text("mock checkpoint", encoding="utf-8")
            retriever = FakeRetriever()
            policy, calls = fake_policy(builder.RolloutSettings(), retriever)
            judge = FakeJudge()
            run_dir = root / "run"
            args = [
                "--candidates", str(candidates), "--taxonomy", str(taxonomy),
                "--sft-model", str(model), "--output-dir", str(run_dir), "--count", "2",
                "--retriever-url", "http://mock", "--retriever-revision", "fixture",
            ]
            for name, path in exclusions.items():
                args += [f"--exclude-{name}", str(path)]
            with patch.object(builder, "CodexJudge", return_value=judge), patch.object(
                builder, "open_policy", return_value=policy,
            ) as opened_policy:
                builder.main(args)
                count_before_resume = len(calls), len(judge.calls), len(retriever.queries)
                builder.main(args)
                self.assertEqual(count_before_resume, (len(calls), len(judge.calls), len(retriever.queries)))
                opened_policy.assert_called_once()

            summary = json.loads((run_dir / "summary.json").read_text())
            self.assertEqual(summary["filtered"]["overlap"], 4)
            self.assertEqual(summary["chosen_origins"], {"sft_resample": 1, "teacher": 1})
            audits = {row["source"]["source_id"]: row for _, row in jsonl(run_dir / "audit.jsonl")}
            self.assertEqual(len(audits["paris"]["initial_rollouts"]), 4)
            paris = audits["paris"]["decisions"][0]
            self.assertEqual(paris["segment_index"], 2)
            self.assertTrue(paris["prompt_text"].endswith("</information>\n"))
            self.assertEqual(len(paris["trials"]), 4)
            self.assertEqual(paris["trials"][0]["local_gate"]["reason"], "terminal_gate_failed")
            holmes = audits["holmes"]["decisions"][0]
            self.assertTrue(all(trial["em"] == 1 and not trial["accepted"] for trial in holmes["trials"][:4]))
            repaired = holmes["trials"][-1]
            self.assertTrue(repaired["accepted"])
            observation = repaired["generated_segments"][1]
            self.assertEqual(observation["documents"][0]["document_id"], "holmes")
            self.assertIn("Sherlock Holmes creator", retriever.queries)
            self.assertEqual(repaired["generated_segments"][2]["text"], action("answer", "Arthur Conan Doyle"))

            # Load both generated pairs through the actual trainer's preflight.
            dataset = AetherSearchDPODataset(
                str(run_dir / "pairs.jsonl"), policy.tokenizer, expected_num_samples=2,
                expected_sha256=summary["pairs_sha256"],
            )
            self.assertEqual(len(dataset), 2)


if __name__ == "__main__":
    unittest.main()
