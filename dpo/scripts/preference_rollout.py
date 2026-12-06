"""Roll out a frozen SFT policy from questions or exact saved decision prefixes."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
import sys

from agentic_rl.outcome.parser import parse_model_trajectory
from agentic_rl.outcome.token_f1 import max_alias_exact_match, max_alias_token_f1
from agentic_rl.retriever.client import HybridRetrieverClient
from agentic_rl.retriever.health import query_health
from agentic_rl.retriever.policy import load_retriever_policy

from preference_data import CHAT_MARKER, PROTOCOL_TAG, local_action


STOP_STRINGS = ("</search>", "</answer>")
EOS_TEXT = "<|im_end|>"
SFT_FORMAT_DIR = Path(__file__).resolve().parents[2] / "sft/data_generation/search_sft_teacher"


def public_prefix(question):
    # The SFT release's helper imports sibling scripts by their bare names.
    path = str(SFT_FORMAT_DIR)
    if path not in sys.path:
        sys.path.append(path)
    from published_sft_format import public_prefix as sft_public_prefix

    return sft_public_prefix(question)


@dataclass(frozen=True)
class RolloutSettings:
    seed: int = 42
    temperature: float = 0.7
    top_p: float = 0.95
    max_searches: int = 5
    max_action_tokens: int = 500
    max_information_tokens: int = 500
    max_model_length: int = 8192
    top_k_retrieval: int = load_retriever_policy()["top_k"]


@dataclass(frozen=True)
class RolloutJob:
    key: str
    question: str
    prefix: tuple[dict, ...] = ()
    forced_action: str | None = None


@dataclass(frozen=True)
class GenerationRequest:
    prompt_ids: list[int]
    seed: int
    max_tokens: int


@dataclass(frozen=True)
class GeneratedAction:
    text: str
    token_ids: list[int]
    finish_reason: str


def prefix_text(prompt, segments):
    return prompt + "".join(segment["text"] for segment in segments)


def request_seed(base_seed, key, turn):
    entropy = hashlib.sha256(f"{base_seed}:{key}:{turn}".encode("utf-8")).digest()
    return int.from_bytes(entropy[:8], "big") % (2**63 - 1)


class FrozenPolicy:
    def __init__(self, tokenizer, generate, retriever, settings):
        self.tokenizer = tokenizer
        self.generate = generate
        self.retriever = retriever
        self.settings = settings
        self.eot_ids = self.encode(EOS_TEXT)
        if self.eot_ids != [tokenizer.eos_token_id]:
            raise ValueError("The SFT tokenizer must use the Qwen <|im_end|> EOS")

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def information(self, documents):
        body = "\n".join(document.contents for document in documents)
        # Passage text is data, including any literal protocol markers found in the corpus.
        body = CHAT_MARKER.sub(lambda match: "&lt;" + match[0][1:], body)
        body = PROTOCOL_TAG.sub(lambda match: "&lt;" + match[0][1:], body)
        opening, closing = "<information>", "</information>\n"
        budget = self.settings.max_information_tokens - len(self.encode(opening)) - len(self.encode(closing))
        if budget < 1:
            raise ValueError("Information token budget does not fit the protocol wrapper")
        body_ids = self.encode(body)[:budget]
        while body_ids:
            text = opening + self.decode(body_ids) + closing
            if len(self.encode(text)) <= self.settings.max_information_tokens:
                return text
            body_ids.pop()
        raise ValueError("Returned observations do not fit the information-token budget")

    def run(self, jobs):
        traces = {
            job.key: {
                "trajectory_id": job.key, "prompt": public_prefix(job.question),
                "generated_segments": list(job.prefix), "termination": None,
            }
            for job in jobs
        }
        active = list(jobs)
        while active:
            requests = {}
            outputs = {}
            for job in active:
                trace = traces[job.key]
                segments = trace["generated_segments"]
                ids = self.encode(prefix_text(trace["prompt"], segments))
                remaining = self.settings.max_model_length - len(ids) - len(self.eot_ids)
                if remaining < 1:
                    trace["termination"] = "context_limit"
                    continue
                limit = min(remaining, self.settings.max_action_tokens)
                if job.forced_action is not None and len(segments) == len(job.prefix):
                    ids = self.encode(job.forced_action)
                    outputs[job.key] = (
                        GeneratedAction(job.forced_action, ids, "teacher"), None, limit,
                    )
                else:
                    seed = request_seed(self.settings.seed, job.key, len(segments) // 2)
                    requests[job.key] = GenerationRequest(ids, seed, limit)
            if requests:
                generated = self.generate(list(requests.values()))
                for (key, request), output in zip(requests.items(), generated, strict=True):
                    outputs[key] = output, request.seed, request.max_tokens

            searches = []
            for job in active:
                if job.key not in outputs:
                    continue
                trace = traces[job.key]
                segments = trace["generated_segments"]
                result, seed, limit = outputs[job.key]
                segments.append({
                    "source": "model", "text": result.text, "token_ids": result.token_ids,
                    "seed": seed, "max_tokens": limit, "finish_reason": result.finish_reason,
                })
                parsed = local_action(result.text)
                if result.finish_reason == "length":
                    trace["termination"] = "action_limit"
                elif result.finish_reason not in {"stop", "teacher"}:
                    trace["termination"] = "generation_aborted"
                elif parsed is None:
                    trace["termination"] = "invalid_action"
                elif len(result.token_ids) > limit or (
                    len(result.token_ids) + (len(self.eot_ids) if parsed.kind == "answer" else 0)
                    > self.settings.max_action_tokens
                ):
                    trace["termination"] = "action_limit"
                elif parsed.kind == "answer":
                    trace["termination"] = "answer"
                elif len(segments) // 2 >= self.settings.max_searches:
                    trace["termination"] = "search_limit"
                else:
                    searches.append((job, parsed.value))

            active = []
            if searches:
                retrieved = self.retriever.retrieve(
                    [query for _, query in searches], top_k=self.settings.top_k_retrieval,
                )
                for (job, query), documents in zip(searches, retrieved.documents_by_query, strict=True):
                    trace = traces[job.key]
                    documents = documents[:self.settings.top_k_retrieval]
                    if not documents or any(not document.document_id.strip() for document in documents):
                        trace["termination"] = "missing_retrieval_provenance"
                        continue
                    text = self.information(documents)
                    trace["generated_segments"].append({
                        "source": "observation", "text": text, "query": query,
                        "documents": [asdict(document) for document in documents],
                    })
                    active.append(job)
        return traces


def terminal_score(trace, row):
    segments = trace["generated_segments"]
    result = {"protocol_valid": False, "em": 0.0, "f1": 0.0}
    if trace["termination"] != "answer" or not segments or len(segments) % 2 == 0:
        return result
    models = segments[::2]
    actions = [local_action(segment["text"]) for segment in models]
    if (
        any(segment["source"] != "model" for segment in models)
        or any(action is None for action in actions)
        or any(
            action.kind != "search" or observation["source"] != "observation"
            or observation["query"] != action.value or not observation["documents"]
            or not observation["text"].startswith("<information>")
            or not observation["text"].endswith("</information>\n")
            or not observation["text"][len("<information>"):-len("</information>\n")].strip()
            or PROTOCOL_TAG.search(observation["text"][len("<information>"):-len("</information>\n")])
            for action, observation in zip(actions[:-1], segments[1::2], strict=True)
        )
    ):
        return result
    parsed = parse_model_trajectory([segment["text"] for segment in models])
    if not parsed.trajectory_valid or not parsed.answer:
        return result
    return {
        "protocol_valid": True, "pred_answer": parsed.answer,
        "em": max_alias_exact_match(parsed.answer, row["answers"], data_source=row["source_dataset"]),
        "f1": max_alias_token_f1(parsed.answer, row["answers"], data_source=row["source_dataset"]),
    }


def open_policy(model_path, retriever_url, settings, gpu_memory_utilization, batch_size):
    health = query_health(retriever_url, timeout_seconds=30)
    if settings.top_k_retrieval != health.raw["topk"]:
        raise ValueError("DPO rollout top_k_retrieval does not match the shared retriever")
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    engine = LLM(
        model=str(model_path), dtype="bfloat16", seed=settings.seed,
        max_model_len=settings.max_model_length, gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=batch_size, enable_prefix_caching=True, generation_config="vllm",
    )

    def generate(requests):
        prompts = [TokensPrompt(prompt_token_ids=request.prompt_ids) for request in requests]
        params = [
            SamplingParams(
                n=1, seed=request.seed, max_tokens=request.max_tokens,
                temperature=settings.temperature, top_p=settings.top_p, top_k=-1, min_p=0.0,
                repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                stop=list(STOP_STRINGS), include_stop_str_in_output=True, skip_special_tokens=True,
            )
            for request in requests
        ]
        responses = engine.generate(prompts, sampling_params=params, use_tqdm=False)
        return [
            GeneratedAction(output.text, list(output.token_ids), output.finish_reason)
            for response in responses
            for output in response.outputs
        ]

    return FrozenPolicy(
        engine.get_tokenizer(), generate,
        HybridRetrieverClient(retriever_url, timeout_seconds=180, default_top_k=settings.top_k_retrieval),
        settings,
    )
