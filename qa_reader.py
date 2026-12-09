"""Contextual extractive Question-Answering reader using DistilBERT-SQuAD."""

from __future__ import annotations

import time
from typing import Any

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

QA_MODEL_NAME = "distilbert-base-cased-distilled-squad"


class ExtractiveQAReader:
    """Extractive QA reader that pinpoints answer spans in retrieved passages."""

    def __init__(self, model_name: str = QA_MODEL_NAME) -> None:
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.model.eval()

    def _predict_span(self, question: str, context: str, max_answer_tokens: int = 35) -> dict[str, Any]:
        """Run DistilBERT QA over a single (question, context) pair and return span + score."""
        encoded = self.tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=512,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offset_mapping = encoded.pop("offset_mapping")[0].tolist()
        sequence_ids = encoded.sequence_ids(0)

        with torch.no_grad():
            outputs = self.model(**encoded)

        start_probs = torch.softmax(outputs.start_logits[0], dim=-1)
        end_probs = torch.softmax(outputs.end_logits[0], dim=-1)

        # Restrict candidate tokens to the context passage (sequence_id == 1)
        context_indices = [i for i, sid in enumerate(sequence_ids) if sid == 1]
        if not context_indices:
            return {"answer": "", "confidence": 0.0, "start": 0, "end": 0}

        best_score = -1.0
        best_start_tok = context_indices[0]
        best_end_tok = context_indices[0]

        for s in context_indices:
            s_prob = float(start_probs[s])
            max_e = min(s + max_answer_tokens, context_indices[-1] + 1)
            for e in range(s, max_e):
                if sequence_ids[e] != 1:
                    break
                score = s_prob * float(end_probs[e])
                if score > best_score:
                    best_score = score
                    best_start_tok = s
                    best_end_tok = e

        char_start = int(offset_mapping[best_start_tok][0])
        char_end = int(offset_mapping[best_end_tok][1])
        answer = context[char_start:char_end].strip()

        return {
            "answer": answer,
            "confidence": round(max(0.0, min(1.0, best_score)) * 100.0, 2),
            "start": char_start,
            "end": char_end,
        }

    def answer_question(
        self,
        query: str,
        passages: list[dict[str, Any]],
        max_passages: int = 3,
    ) -> dict[str, Any]:
        """Run extractive QA over top passages and return the best answer span."""
        start_time = time.perf_counter()

        if not query.strip() or not passages:
            return {
                "answer": "No relevant passages available to extract an answer.",
                "confidence": 0.0,
                "start": 0,
                "end": 0,
                "chunk_id": None,
                "doc_name": None,
                "page_or_section": None,
                "inference_time_ms": 0.0,
                "passage_spans": {},
            }

        candidates = passages[:max_passages]
        best_result: dict[str, Any] | None = None
        passage_spans: dict[int, dict[str, Any]] = {}

        for passage in candidates:
            context = passage["text"]
            if not context.strip():
                continue

            out = self._predict_span(query, context)
            if not out["answer"]:
                continue

            retrieval_score = float(passage.get("score", 1.0))
            combined_rank_score = (retrieval_score ** 2) * (0.15 + (out["confidence"] / 100.0))

            span_info = {
                "answer": out["answer"],
                "confidence": out["confidence"],
                "start": out["start"],
                "end": out["end"],
                "chunk_id": passage["chunk_id"],
                "doc_name": passage["doc_name"],
                "page_or_section": passage["page_or_section"],
                "_rank_score": combined_rank_score,
            }
            passage_spans[passage["chunk_id"]] = {
                k: v for k, v in span_info.items() if k != "_rank_score"
            }

            if best_result is None or combined_rank_score > best_result["_rank_score"]:
                best_result = span_info

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        if best_result is None:
            return {
                "answer": "Unable to extract an answer from the retrieved passages.",
                "confidence": 0.0,
                "start": 0,
                "end": 0,
                "chunk_id": None,
                "doc_name": None,
                "page_or_section": None,
                "inference_time_ms": elapsed_ms,
                "passage_spans": {},
            }

        clean_best = {k: v for k, v in best_result.items() if k != "_rank_score"}
        return {
            **clean_best,
            "inference_time_ms": elapsed_ms,
            "passage_spans": passage_spans,
        }
