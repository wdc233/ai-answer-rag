"""服务层：使用 ragas 评测 RAG 问答质量。

读取 tests/eval_dataset.jsonl（每行 {"question": ..., "ground_truth": ...}），
对每个问题跑 RAG，计算：
  - answer_correctness  答案正确性
  - context_recall      上下文召回
  - context_precision   上下文精确度

评测用的 LLM 与 embedding 同样指向本地部署服务（OpenAI 兼容）。

用法：
    python -m app.service.eval_service
"""
from __future__ import annotations

import json
from pathlib import Path

from datasets import Dataset
from langchain_community.chat_models import ChatOpenAI
from langchain_community.embeddings import OpenAIEmbeddings
from ragas import evaluate
from ragas.metrics import answer_correctness, context_precision, context_recall

from app.config import get_settings
from app.service.rag_service import create_query_engine, load_index

# 项目根 / tests / eval_dataset.jsonl
EVAL_FILE = (
    Path(__file__).resolve().parents[2] / "tests" / "eval_dataset.jsonl"
)


def _load_dataset() -> list[dict]:
    samples = []
    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def run() -> None:
    cfg = get_settings()
    index = load_index(cfg)
    engine = create_query_engine(index, cfg, streaming=False)

    samples = _load_dataset()
    questions, answers, contexts, ground_truths = [], [], [], []
    for item in samples:
        q = item["question"]
        response = engine.query(q)
        questions.append(q)
        answers.append(str(response))
        contexts.append([n.node.get_content() for n in response.source_nodes])
        ground_truths.append(item["ground_truth"])

    dataset = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )

    # 评测模型同样走本地 OpenAI 兼容服务
    eval_llm = ChatOpenAI(
        model=cfg.llm_model,
        openai_api_base=cfg.llm_base_url,
        openai_api_key=cfg.llm_api_key,
        temperature=0,
    )
    eval_embeddings = OpenAIEmbeddings(
        model=cfg.embed_model,
        openai_api_base=cfg.embed_base_url,
        openai_api_key=cfg.embed_api_key,
    )

    score = evaluate(
        dataset=dataset,
        metrics=[answer_correctness, context_recall, context_precision],
        llm=eval_llm,
        embeddings=eval_embeddings,
    )
    print(score.to_pandas().to_string())


if __name__ == "__main__":
    run()
