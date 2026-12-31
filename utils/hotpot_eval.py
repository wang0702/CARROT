import argparse
import json
import time
from typing import Callable, Tuple

if __package__:
    from .eval import calculate_f1
else:
    from eval import calculate_f1


def setup_llama_index():
    from llama_index.core import Settings
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from llama_index.llms.ollama import Ollama

    Settings.embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-large-en-v1.5", embed_batch_size=16
    )
    Settings.llm = Ollama(model="llama3", request_timeout=90.0)


def query_with_vector_search(document: str, query: str) -> Tuple[str, float]:
    from llama_index.core import VectorStoreIndex
    from llama_index.core.schema import Document

    start = time.perf_counter()
    index = VectorStoreIndex.from_documents([Document(text=document)])
    response = index.as_query_engine().query(query)
    return str(response), time.perf_counter() - start


def process_single_qa(qa_item: dict, retrieval_method: Callable) -> dict:
    context = "".join(f"{title}: {sentence}\n"
                      for title, sentences in qa_item["context"] for sentence in sentences)
    response, latency = retrieval_method(context, qa_item["question"])
    metrics = calculate_f1(response, qa_item["answer"])
    metrics["latency"] = latency
    return metrics


def evaluate_hotpot_qa(file_path, retrieval_method=query_with_vector_search, *, limit=None):
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    with open(file_path, encoding="utf-8") as source:
        data = json.load(source)
    if not isinstance(data, list) or not data:
        raise ValueError("Expected a nonempty HotpotQA list")
    total = len(data)
    if limit is not None:
        data = data[:limit]
    for i, item in enumerate(data, 1):
        if not isinstance(item.get("answer"), str) or not item["answer"].strip():
            raise ValueError(f"Row {i} has no reference answer. Use a labeled split for F1/EM.")
    if retrieval_method is query_with_vector_search:
        setup_llama_index()

    sums = dict.fromkeys(("em", "f1", "precision", "recall", "latency"), 0.0)
    for item in data:
        metrics = process_single_qa(item, retrieval_method)
        for name in sums:
            sums[name] += metrics[name]
    return {"num_questions": len(data), "total_questions": total, "limit": limit,
            **{name: value / len(data) for name, value in sums.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file_path")
    parser.add_argument("--limit", type=int, help="Debug only: evaluate the first N rows")
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate_hotpot_qa(args.file_path, limit=args.limit), indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
