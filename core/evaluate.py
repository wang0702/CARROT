import argparse
import ast
import concurrent.futures
import itertools
import json
import logging
import os
import uuid
import warnings
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd


def summarize_runs(paths, id_column="Question", expected_count=None):
    if not paths:
        raise ValueError("Supply a CSV for each run")
    metrics = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    runs = []
    query_ids = None
    for path in paths:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=[id_column, *metrics])
        ids = df[id_column].str.strip()
        if id_column in metrics or df.empty or ids.eq("").any() or not ids.is_unique:
            raise ValueError(f"{path}: expected one prediction per unique {id_column}")
        if expected_count is not None and len(df) != expected_count:
            raise ValueError(f"{path}: expected {expected_count} queries, found {len(df)}")
        if query_ids is None:
            query_ids = set(ids)
        elif query_ids != set(ids):
            raise ValueError(f"{path}: query IDs differ across runs")
        scores = df[metrics].apply(pd.to_numeric)
        if scores.isna().any().any() or not ((scores >= 0) & (scores <= 1)).all().all():
            raise ValueError(f"{path}: expected ROUGE scores in [0, 1]")
        runs.append({"file": str(path), **scores.mean().to_dict()})
    return {"num_questions": len(query_ids), "runs": runs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Average each run independently.")
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--id-column", default="Question")
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize_runs(args.runs, args.id_column, args.expected_count), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    raise SystemExit


import requests
import torch
from FlagEmbedding import FlagReranker
from datasets import load_dataset
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    VectorStoreIndex,
)
from llama_index.core import load_index_from_storage, StorageContext, QueryBundle
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from llama_index.llms.ollama import Ollama
from rouge import Rouge
from rouge_score import rouge_scorer
from tqdm import tqdm

from core import config
try:
    from NodeAgent import initialize_query_engine
    from NodeAgent3 import NodeClassifier
    from NodeSelector import NodeSelector
    from raptor import RetrievalAugmentation, RetrievalAugmentationConfig, SBertEmbeddingModel
    from raptor.QAModels import GroqQAModelV2
    from raptor.SummarizationModels import GroqSummarizationModel
    from raptor.utils import HTTPHandler, calculate_max_rouge_scores, calculate_rouge_scores
except ImportError:
    pass

os.environ["OPENAI_API_KEY"] = config.API_KEY_1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_logger(name, log_file, level=logging.INFO):
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def summarize_documents(selector, question, nodes):
    summarize_topk_base = f"Question: {question}\n"
    for item in nodes:
        item_str = selector.get_formatted_sources_without_question([item])
        item_summarized = selector.summarize_text(text=item_str)
        summarize_topk_base += f"Document: {item_summarized}\n"
    return summarize_topk_base


def evaluate_model_base(filepath, logger):
    df = pd.read_csv(filepath)
    df['nodes_ranking'] = df['nodes_ranking'].apply(ast.literal_eval)
    topk_rouge_scores = {"rouge1": [], "rouge2": [], "rougeL": []}
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

    selector = NodeSelector()

    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="QA rows"):
        question = row['question']
        answer = row['answer']
        nodes = row['nodes_ranking'][:7]

        summarize_topk_base = summarize_documents(selector, question, nodes)
        best_choice_res_base = selector.send_request_to_openai(prompt=summarize_topk_base)
        rouge_score_base = scorer.score(answer, best_choice_res_base)
        for rouge_metric in topk_rouge_scores.keys():
            if rouge_score_base[rouge_metric] != 1:
                topk_rouge_scores[rouge_metric].append(rouge_score_base[rouge_metric].fmeasure)

        logger.info(f'Best choice base score: {rouge_score_base}')

    average_best_choice_base = {k: mean(v) for k, v in topk_rouge_scores.items()}
    logger.info(f'Average base topk retrieval Rouge-1 score: {average_best_choice_base["rouge1"]}')
    logger.info(f'Average base topk retrieval Rouge-2 score: {average_best_choice_base["rouge2"]}')
    logger.info(f'Average base topk retrieval Rouge-L score: {average_best_choice_base["rougeL"]}')


def process_combinations(question, nodes, classifier):
    combinations = NodeSelector.generate_combinations(nodes=nodes)
    top_choices = []

    for combination in tqdm(combinations, desc="Processing Combinations"):
        formatted_sources = NodeSelector.get_formatted_sources(question=question, node_combination=combination)
        rouge_score = classifier.predict_rouge(formatted_sources)
        rouge_score = float(rouge_score)
        top_choices.append((combination, rouge_score))
        top_choices = sorted(top_choices, key=lambda x: x[1], reverse=True)[:5]

    return top_choices


def evaluate_model_t5(filepath, model_path, logger):
    df = pd.read_csv(filepath)
    df['nodes_ranking'] = df['nodes_ranking'].apply(ast.literal_eval)
    topk_rouge_scores = {"rouge1": [], "rouge2": [], "rougeL": []}
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

    classifier = NodeClassifier(filepath)
    classifier.load_model(model_path)

    selector = NodeSelector()

    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="QA rows"):
        question = row['question']
        answer = row['answer']
        nodes = row['nodes_ranking'][:7]

        best_choices = process_combinations(question, nodes, classifier)

        summarize_topk_base = f"Question: {question}\n"
        for best_choice, _ in best_choices:
            for item in best_choice:
                item_str = selector.get_formatted_sources_without_question([item])
                item_summarized = selector.summarize_text(text=item_str)
                summarize_topk_base += f"Document: {item_summarized}\n"

        best_choice_res_base = selector.send_request_to_openai(prompt=summarize_topk_base)
        rouge_score_base = scorer.score(answer, best_choice_res_base)
        for rouge_metric in topk_rouge_scores.keys():
            if rouge_score_base[rouge_metric] != 1:
                topk_rouge_scores[rouge_metric].append(rouge_score_base[rouge_metric].fmeasure)

        logger.info(f'Best choice T5 score: {rouge_score_base}')

    average_best_choice_base = {k: mean(v) for k, v in topk_rouge_scores.items()}
    logger.info(f'Average T5 model retrieval Rouge-1 score: {average_best_choice_base["rouge1"]}')
    logger.info(f'Average T5 model retrieval Rouge-2 score: {average_best_choice_base["rouge2"]}')
    logger.info(f'Average T5 model retrieval Rouge-L score: {average_best_choice_base["rougeL"]}')


def evaluate_model_gru(filepath, logger):
    pass


def load_data_and_embedding():
    from FlagEmbedding import BGEM3FlagModel
    model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=True)

    df = pd.read_csv(
        '/home/wang/Downloads/auto_tuning4rag/raptor/tree_index_llama3/llama3_train_set/evaluation_results_without_embeddings.csv')
    filtered_df = df[df['rougeL'] != 0].copy()

    context_embeddings = []

    for index, row in tqdm(filtered_df.iterrows(), total=filtered_df.shape[0], desc="Encoding contexts"):
        context = row['context']
        embedding = model.encode([context],
                                 batch_size=1,
                                 max_length=8192,
                                 )['dense_vecs']
        context_embeddings.append(embedding[0])

    filtered_df['context_embedding'] = context_embeddings

    filtered_df.to_pickle(
        '/home/wang/Downloads/auto_tuning4rag/raptor/tree_index_llama3/llama3_train_set/evaluation_results_with_embeddings.pkl')

    print("Embeddings added and DataFrame saved.")


def evaluate_tree(start_index=0, end_index=None, logger=None, *, oracle=False):
    if not oracle:
        raise ValueError("Gold-based tree analysis requires oracle=True")

    df = pd.read_pickle('narrativeqa_data.pkl')
    df = df[start_index:end_index]

    embedding_model = SBertEmbeddingModel()

    RAC = RetrievalAugmentationConfig(
        summarization_model=GroqSummarizationModel(),
        qa_model=GroqQAModelV2(),
        embedding_model=embedding_model
    )

    results = []
    baseline_rouge_scores = {'rouge-1': [], 'rouge-2': [], 'rouge-l': []}
    ours_rouge_scores = {'rouge-1': [], 'rouge-2': [], 'rouge-l': []}

    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="QA rows"):
        print(f'Processing index: {index}')

        id_value = row['id']
        pkl_path = f"/home_nfs/ziting/auto_tuning4rag/raptor/tree_index_llama3/{id_value}.pkl"

        if not os.path.exists(pkl_path):
            raise FileNotFoundError(pkl_path)

        RA = RetrievalAugmentation(tree=pkl_path, config=RAC)

        question = row['question']
        answer_gt = row['answer']

        best_answer, best_base_rouge_scores, best_rouge_scores = RA.answer_question_with_combinations(
            question=question['text'],
            answer_ground_truth=answer_gt,
            logger=logger
        )

        if best_answer is None:
            raise ValueError(f"No oracle answer for row {index}")

        for key in baseline_rouge_scores.keys():
            baseline_rouge_scores[key].append(best_base_rouge_scores[key])
            ours_rouge_scores[key].append(best_rouge_scores[key])

        results.append({
            'index': index,
            'question': question,
            'ground_truth': answer_gt,
            'best_answer': best_answer
        })

    average_baseline_rouge = {k: np.mean(v) for k, v in baseline_rouge_scores.items()}
    average_ours_rouge = {k: np.mean(v) for k, v in ours_rouge_scores.items()}

    if logger:
        logger.info(f"Average Baseline ROUGE scores: {average_baseline_rouge}")
        logger.info(f"Oracle diagnostic ROUGE scores: {average_ours_rouge}")

    print(f"Average Baseline ROUGE scores: {average_baseline_rouge}")
    print(f"Oracle diagnostic ROUGE scores: {average_ours_rouge}")

    return results


def save_combinations_only(logger, start_index, end_index):
    try:
        df = load_df_base_id()
        df = df[start_index:end_index]
        embedding_model = SBertEmbeddingModel()

        RAC = RetrievalAugmentationConfig(
            summarization_model=GroqSummarizationModel(),
            qa_model=GroqQAModelV2(),
            embedding_model=embedding_model
        )
        results = []

        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

        for index, (i, row) in enumerate(tqdm(df.iterrows(), total=df.shape[0], desc="Processing rows"),
                                         start=start_index):
            try:
                print('Processing index:', i)
                question = row['question']
                answer_gt = row['answer']
                doc_id = row['document']['id']
                reference = row['document']['text']

                RA = RetrievalAugmentation(
                    tree=f'/home/wang/Downloads/auto_tuning4rag/raptor/tree_index_llama3_id/{doc_id}.pkl',
                    config=RAC
                )
                res_baseline = RA.answer_question(question=question['text'], top_k=8)

                baseline_rouge1, baseline_rouge2, baseline_rougeL = calculate_max_rouge_scores(res_baseline, answer_gt,
                                                                                               scorer)

                res_df = RA.get_train_combinations(question=question['text'], answer_ground_truth=answer_gt, top_k=10,
                                                   logger=logger)

                logger.info("Training example %s: baseline ROUGE-1=%s, ROUGE-2=%s, ROUGE-L=%s",
                            i, baseline_rouge1, baseline_rouge2, baseline_rougeL)

                batch_id = str(uuid.uuid4())
                res_df['batch_id'] = batch_id

                res_df.loc[0, 'reference'] = reference

                results.append(res_df)
            except Exception as e:
                logger.error(f"Error processing index {i}: {e}")

        if results:
            results_df = pd.concat(results, ignore_index=True)
            results_df.to_csv(
                f'/home/wang/Downloads/auto_tuning4rag/raptor/tree_index_llama3/llama3_train_set/new_train_set_with_embeddings_{index - (index % 1000)}_{index}.csv',
                index=False
            )

    except Exception as e:
        logger.error(f"Error in save_combinations_only function: {e}")


def load_tree_and_evaluate_subset(logger, enable_combinations=False, *, oracle=False):
    if not oracle:
        raise ValueError("Gold-based combination analysis requires oracle=True")
    dataset = load_dataset("deepmind/narrativeqa")
    df_test = dataset['test'].to_pandas()

    embedding_model = SBertEmbeddingModel()

    RAC = RetrievalAugmentationConfig(
        summarization_model=GroqSummarizationModel(),
        qa_model=GroqQAModelV2(),
        embedding_model=embedding_model
    )

    results = []
    baseline_rouge_scores = {'rouge-1': [], 'rouge-2': [], 'rouge-l': []}
    ours_rouge_scores = {'rouge-1': [], 'rouge-2': [], 'rouge-l': []}
    hyde_rouge_scores = {'rouge-1': [], 'rouge-2': [], 'rouge-l': []}
    combinations_rouge_scores = {'rouge-1': [], 'rouge-2': [], 'rouge-l': []}

    for index, row in tqdm(df_test.iterrows(), total=df_test.shape[0], desc="QA rows"):
        llm = Groq(model="llama3-70b-8192", api_key=config.API_KEY_GROQ)

        document_id = row['document']['id']
        print(f'Processing document ID: {document_id}')
        document = row['document']['text']
        question = row['question']
        answer_gt = row['answers'].tolist()

        tree_path = f'/home/wang/Downloads/auto_tuning4rag/raptor/tree_llama3_test_narr/{document_id}.pkl'
        RA = RetrievalAugmentation(
            tree=tree_path,
            config=RAC
        )

        best_answer_mlp, best_base_rouge_scores, best_rouge_scores_mlp, best_rouge_scores_hyde, best_rouge_scores_combinations = RA.answer_question_with_combinations(
            question=question['text'],
            answer_ground_truth=answer_gt,
            logger=logger
        )

        if best_answer_mlp is None:
            raise ValueError(f"No oracle answer for row {index}")

        for key in baseline_rouge_scores.keys():
            baseline_rouge_scores[key].append(best_base_rouge_scores[key])
            ours_rouge_scores[key].append(best_rouge_scores_mlp[key])
            hyde_rouge_scores[key].append(best_rouge_scores_hyde[key])
            if enable_combinations:
                combinations_rouge_scores[key].append(best_rouge_scores_combinations[key])

        results.append({
            'index': document_id,
            'question': question,
            'ground_truth': answer_gt,
            'best_answer': best_answer_mlp
        })

    average_baseline_rouge = {k: np.mean(v) for k, v in baseline_rouge_scores.items()}
    average_ours_rouge = {k: np.mean(v) for k, v in ours_rouge_scores.items()}
    average_hyde_rouge = {k: np.mean(v) for k, v in hyde_rouge_scores.items()}
    average_combinations_rouge = {k: np.mean(v) for k, v in
                                  combinations_rouge_scores.items()} if enable_combinations else None

    logger.info(f"Average Baseline ROUGE scores: {average_baseline_rouge}")
    logger.info(f"Oracle diagnostic ROUGE scores: {average_ours_rouge}")
    logger.info(f"Average HYDE ROUGE scores: {average_hyde_rouge}")
    if enable_combinations:
        logger.info(f"Oracle combinations ROUGE scores: {average_combinations_rouge}")

    print(f"Average Baseline ROUGE scores: {average_baseline_rouge}")
    print(f"Oracle diagnostic ROUGE scores: {average_ours_rouge}")
    print(f"Average HYDE ROUGE scores: {average_hyde_rouge}")
    if enable_combinations:
        print(f"Oracle combinations ROUGE scores: {average_combinations_rouge}")

    return results


class MCTS:
    def __init__(self, reranker, iterations=1000):
        self.reranker = reranker
        self.iterations = iterations

    def selection(self, node):
        while node.is_fully_expanded():
            node = node.best_child()
        return node

    def expansion(self, node, possible_combinations):
        expanded_nodes = []
        if node.state is None:
            expanded_nodes.append(node.expand(possible_combinations[0]))
        else:
            for combination in possible_combinations:
                if combination not in [child.state for child in node.children]:
                    expanded_nodes.append(node.expand(combination))
                    if len(expanded_nodes) >= 3:
                        break
        return expanded_nodes

    def simulation(self, combination, question):
        scores = []
        for state in combination:
            score = self.reranker.compute_score([[question, state]])
            scores.append(score)
        total_score = np.sum(scores)
        return total_score

    def backtracking(self, node, reward):
        while node is not None:
            node.update(reward)
            node = node.parent

    def search(self, root, question, possible_combinations):
        for _ in range(self.iterations):
            node = self.selection(root)
            expanded_nodes = self.expansion(node, possible_combinations)
            for expanded_node in expanded_nodes:
                if expanded_node.state is not None:
                    reward = self.simulation(expanded_node.state, question)
                    self.backtracking(expanded_node, reward)

        best_node = root.best_child(c_param=0)
        return best_node


class MCTSNode:
    def __init__(self, state, parent=None):
        self.state = state
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value = 0

    def is_fully_expanded(self):
        if self.state is None:
            return False
        return len(self.children) == len(self.state)

    def best_child(self, c_param=1.2):
        choices_weights = [
            (child.value / child.visits) + c_param * np.sqrt((2 * np.log(self.visits) / child.visits))
            for child in self.children
        ]
        return self.children[np.argmax(choices_weights)]

    def expand(self, state):
        child_node = MCTSNode(state, parent=self)
        self.children.append(child_node)
        return child_node

    def update(self, reward):
        self.visits += 1
        self.value += reward


def process_node(best_node, question, llm, use_llama3, gt_answer, rouge):
    combined_text = " ".join(best_node.state)
    if use_llama3:
        res_vector = llm.answer_question(context=combined_text, question=question)
    else:
        res_vector = llm.complete(
            f"Provide a short and precise answer to the question: {question} Based on given Context: {combined_text}")
        res_vector = res_vector.text

    scores = rouge.get_scores(res_vector, gt_answer)
    return {
        "combined_text": combined_text,
        "res_vector": res_vector,
        "scores": scores
    }


def process_question(row, passages, query_engine_vector, llm, use_llama3, reranker, rouge, c_param):
    question = row['Question']
    relevant_passages = str(row['RelevantPassages']).split(',')

    gt_doc = " ".join([passages[str(row['DocumentID'])][passage_id.strip()] for passage_id in relevant_passages])

    if use_llama3:
        gt_answer = llm.answer_question(context=gt_doc, question=question)
    else:
        gt_answer_com = llm.complete(
            f"Provide a short and precise answer to the question: {question} Based on given Context: {gt_doc} ")
        gt_answer = gt_answer_com.text

    question_bundle = QueryBundle(question)
    nodes = query_engine_vector.retrieve(question_bundle)

    root = MCTSNode(state=None)
    possible_states = [node.text for node in nodes]
    possible_combinations = list(itertools.combinations(possible_states, 3))

    mcts = MCTS(reranker)
    best_node = mcts.search(root, question, possible_combinations)

    result = process_node(best_node, question, llm, use_llama3, gt_answer, rouge)
    combined_text = result["combined_text"]
    res_vector = result["res_vector"]
    scores = result["scores"]

    return {
        "question": question,
        "combined_text": combined_text,
        "res_vector": res_vector,
        "gt_answer": gt_answer,
        "scores": scores
    }


def evaluate_wiki(logger, build_index=False, use_llama3=False):
    wiki_df = pd.read_csv('./WikiPassageQA/queries.tsv', sep='\t')
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5", embed_batch_size=16)

    with open('./WikiPassageQA/document_passages.json', 'r', encoding='utf-8') as file:
        passages = json.load(file)

    if build_index:
        documents = SimpleDirectoryReader('/home/wang/Downloads/auto_tuning4rag/scripts').load_data()
        splitter = SentenceSplitter(chunk_size=1024)
        llm = Ollama(model="llama2", request_timeout=90.0)
        Settings.llm = llm
        reranker = FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=True)

        index = VectorStoreIndex.from_documents(documents=documents)
        index.storage_context.persist(persist_dir='./WikiPassageQA/vector_index_bge')
    else:
        storage_context = StorageContext.from_defaults(persist_dir='./WikiPassageQA/vector_index_bge')
        index = load_index_from_storage(storage_context)

    query_engine_vector = initialize_query_engine(index)

    if use_llama3:
        llm = GroqQAModelV2()
    else:
        llm = Ollama(model="llama2", request_timeout=90.0)

    rouge = Rouge()
    reranker = FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=True)

    def process_row(row, c_param, passages, query_engine_vector, llm, use_llama3, reranker, rouge):
        result = process_question(row, passages, query_engine_vector, llm, use_llama3, reranker, rouge, c_param)
        question = result["question"]
        combined_text = result["combined_text"]
        res_vector = result["res_vector"]
        gt_answer = result["gt_answer"]
        scores = result["scores"]

        return {
            "question": question,
            "combined_text": combined_text,
            "res_vector": res_vector,
            "gt_answer": gt_answer,
            "scores": scores
        }

    c_params = [0.5, 1.0, 1.5, 2.0]

    for c_param in c_params:
        rouge1_f_scores = []
        rouge2_f_scores = []
        rougeL_f_scores = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(process_row, row, c_param, passages, query_engine_vector, llm, use_llama3, reranker,
                                rouge) for idx, row in wiki_df.iterrows()]
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures),
                               desc=f"QA rows (c_param={c_param})"):
                result = future.result()
                question = result["question"]
                combined_text = result["combined_text"]
                res_vector = result["res_vector"]
                gt_answer = result["gt_answer"]
                scores = result["scores"]

                rouge1_f_scores.append(scores[0]['rouge-1']['f'])
                rouge2_f_scores.append(scores[0]['rouge-2']['f'])
                rougeL_f_scores.append(scores[0]['rouge-l']['f'])

                logger.info(f"c_param: {c_param}")
                logger.info(f"Question: {question}")
                logger.info(f"Combined Text: {combined_text}")
                logger.info(f"LLM Response: {res_vector}")
                logger.info(f"Ground Truth Answer: {gt_answer}")
                logger.info(f"ROUGE Scores: {scores}")

        logger.info(f"ROUGE-1 F1 Score (c_param={c_param}): {np.mean(rouge1_f_scores)}")
        send_wechat(f"ROUGE-1 F1 Score (c_param={c_param}): {np.mean(rouge1_f_scores)}")

        logger.info(f"ROUGE-2 F1 Score (c_param={c_param}): {np.mean(rouge2_f_scores)}")
        send_wechat(f"ROUGE-2 F1 Score (c_param={c_param}): {np.mean(rouge2_f_scores)}")

        logger.info(f"ROUGE-L F1 Score (c_param={c_param}): {np.mean(rougeL_f_scores)}")
        send_wechat(f"ROUGE-L F1 Score (c_param={c_param}): {np.mean(rougeL_f_scores)}")


def _wiki_baseline_rows(data_dir, limit):
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    root = Path(data_dir)
    queries = pd.read_csv(root / "queries.tsv", sep="\t", dtype=str, keep_default_na=False)
    if queries.empty:
        raise ValueError("No WikiPassageQA queries")
    total = len(queries)
    if limit is not None:
        queries = queries.iloc[:limit]
    with (root / "document_passages.json").open(encoding="utf-8") as source:
        passages = json.load(source)
    rows = []
    for i, row in queries.iterrows():
        doc_id = row["DocumentID"]
        ids = [pid.strip() for pid in row["RelevantPassages"].split(",")]
        qid = row.get("QID", row.get("buQID"))
        if (qid, doc_id, ids) == ("1421", "131", ["68bu"]) and "68bu" not in passages.get(doc_id, {}):
            warnings.warn("WikiPassageQA QID 1421: reading passage 68bu as 68", stacklevel=2)
            ids = ["68"]
        for pid in ids:
            if not passages.get(doc_id, {}).get(pid):
                raise ValueError(f"queries.tsv line {i + 2}: unknown document/passage {doc_id}/{pid}")
        rows.append((row["Question"], " ".join(passages[doc_id][pid] for pid in ids)))
    return rows, total, passages


def evaluate_wiki_baseline(logger, build_index=False, use_llama3=False, *,
                           data_dir=None, limit=None, similarity_top_k=10):
    from llama_index.core import Document

    if similarity_top_k < 1:
        raise ValueError("similarity_top_k must be positive")
    if data_dir is None:
        legacy = Path("WikiPassageQA")
        data_dir = legacy if legacy.is_dir() else Path(__file__).resolve().parents[1] / "data/wikipassage"
    rows, total, passages = _wiki_baseline_rows(data_dir, limit)
    logger.info("WikiPassageQA: %d/%d queries (limit=%s)", len(rows), total, limit)
    index_dir = str(Path(data_dir) / "vector_index_bge")
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5", embed_batch_size=16)
    if build_index:
        documents = [Document(text=text) for doc in passages.values() for text in doc.values()]
        index = VectorStoreIndex.from_documents(documents)
        index.storage_context.persist(persist_dir=index_dir)
    else:
        storage = StorageContext.from_defaults(persist_dir=index_dir)
        index = load_index_from_storage(storage)

    vector_llm = Ollama(model="llama2", request_timeout=90.0)
    engine = index.as_query_engine(llm=vector_llm, similarity_top_k=similarity_top_k)
    if use_llama3:
        from raptor.QAModels import GroqQAModelV2
        llm = GroqQAModelV2()
    else:
        llm = vector_llm
    reranker = FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=True)
    rouge = Rouge()
    metrics = ("rouge-1", "rouge-2", "rouge-l")
    scores = {"reranked": [], "vector": []}

    for question, reference_context in tqdm(rows, desc="QA rows"):
        nodes = engine.retrieve(QueryBundle(question))
        if not nodes:
            raise ValueError(f"No retrieved passages for {question!r}")
        weights = np.atleast_1d(reranker.compute_score([[question, n.text] for n in nodes]))
        top = sorted(range(len(nodes)), key=lambda i: weights[i], reverse=True)[:3]
        context = "  ".join(nodes[i].text for i in top)
        if use_llama3:
            answer = llm.answer_question(context=context, question=question)
        else:
            answer = llm.complete(
                f"Provide a comprehensive and precise answer to the question: {question} Based on given Context: {context}").text
        vector_answer = engine.query(question).response

        if use_llama3:
            reference = llm.answer_question(context=reference_context, question=question)
        else:
            reference = llm.complete(
                f"Provide precise answer to the question: {question} Based on given Context: {reference_context} ").text
        scores["reranked"].append(rouge.get_scores(answer, reference, avg=True))
        scores["vector"].append(rouge.get_scores(vector_answer, reference, avg=True))

    result = {"num_questions": len(rows), "total_questions": total, "limit": limit}
    for method, records in scores.items():
        result[method] = {m: mean(record[m]['f'] for record in records) for m in metrics}
    logger.info("WikiPassageQA results: %s", result)
    return result


def evaluate_llama():
    dataset = load_dataset("deepmind/narrativeqa")
    df_test = dataset['test'].to_pandas()

    llm = Groq(model="llama3-70b-8192", api_key=config.API_KEY_GROQ)
    rouge = Rouge()

    rouge_scores_vector = {
        'rouge-1': [],
        'rouge-2': [],
        'rouge-l': []
    }
    rouge_scores_bm25 = {
        'rouge-1': [],
        'rouge-2': [],
        'rouge-l': []
    }

    for index, row in tqdm(df_test.iterrows(), total=df_test.shape[0], desc="QA rows"):
        document = row['document']['text']
        document_id = row['document']['id']
        question = row['question']['text']
        gt_answers = row['answers']
        gt_texts = [answer['text'] for answer in gt_answers]

        doc_path = f'/home/wang/Downloads/auto_tuning4rag/raptor/narr-txt/{document_id}.txt'
        with open(doc_path, 'w') as f:
            f.write(document)

        documents = SimpleDirectoryReader(
            '/home/wang/Downloads/auto_tuning4rag/raptor/narr-txt').load_data()
        splitter = SentenceSplitter(chunk_size=512)
        nodes = splitter.get_nodes_from_documents(documents)
        index = VectorStoreIndex.from_documents(documents)

        query_engine_vector = initialize_query_engine(index)
        res_vector = query_engine_vector.query(question)
        res_vector = res_vector.response
        vector_rouge = calculate_rouge_scores(res_vector, gt_answers, rouge)
        rouge_scores_vector['rouge-1'].append(vector_rouge['rouge-1'])
        rouge_scores_vector['rouge-2'].append(vector_rouge['rouge-2'])
        rouge_scores_vector['rouge-l'].append(vector_rouge['rouge-l'])

        retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=20)
        reranker = SentenceTransformerRerank(top_n=10, model="BAAI/bge-reranker-base")

        query_engine_bm25 = RetrieverQueryEngine.from_args(
            retriever=retriever,
            node_postprocessors=[reranker],
            llm=llm
        )

        res_bm25 = query_engine_bm25.query(question)
        answer_bm25 = res_bm25.response

        bm25_rouge = calculate_rouge_scores(answer_bm25, gt_answers, rouge)
        rouge_scores_bm25['rouge-1'].append(bm25_rouge['rouge-1'])
        rouge_scores_bm25['rouge-2'].append(bm25_rouge['rouge-2'])
        rouge_scores_bm25['rouge-l'].append(bm25_rouge['rouge-l'])

        print(f"Question: {question}")
        print(f"Vector Method Answer: {res_vector}")
        print(f"BM25 Method Answer: {answer_bm25}")
        print(f"Ground Truths: {gt_texts}")
        print(f"Vector ROUGE Scores: {vector_rouge}")
        print(f"BM25 ROUGE Scores: {bm25_rouge}")

    avg_rouge_vector_1 = sum(rouge_scores_vector['rouge-1']) / len(rouge_scores_vector['rouge-1'])
    avg_rouge_vector_2 = sum(rouge_scores_vector['rouge-2']) / len(rouge_scores_vector['rouge-2'])
    avg_rouge_vector_l = sum(rouge_scores_vector['rouge-l']) / len(rouge_scores_vector['rouge-l'])

    print(f"Average Vector ROUGE-1 F1 Score: {avg_rouge_vector_1}")
    print(f"Average Vector ROUGE-2 F1 Score: {avg_rouge_vector_2}")
    print(f"Average Vector ROUGE-L F1 Score: {avg_rouge_vector_l}")

    avg_rouge_bm25_1 = sum(rouge_scores_bm25['rouge-1']) / len(rouge_scores_bm25['rouge-1'])
    avg_rouge_bm25_2 = sum(rouge_scores_bm25['rouge-2']) / len(rouge_scores_bm25['rouge-2'])
    avg_rouge_bm25_l = sum(rouge_scores_bm25['rouge-l']) / len(rouge_scores_bm25['rouge-l'])

    print(f"Average BM25 ROUGE-1 F1 Score: {avg_rouge_bm25_1}")
    print(f"Average BM25 ROUGE-2 F1 Score: {avg_rouge_bm25_2}")
    print(f"Average BM25 ROUGE-L F1 Score: {avg_rouge_bm25_l}")


def raptor_evaluate():
    dataset = load_dataset("deepmind/narrativeqa")
    df_train = dataset['train'].to_pandas()
    document_id = '01aa10d75658840a478ede17631dba875651c370'
    df_train = df_train[df_train['document']['id'] == document_id]
    RA = RetrievalAugmentation(tree='./raptor/tree_index_llama3_id/01aa10d75658840a478ede17631dba875651c370.pkl')
    answer = RA.answer_question(question=question)

def save_trees_raptor_id():

    dataset = load_dataset("deepmind/narrativeqa")
    df_train = dataset['train'].to_pandas()

    save_dir = "./raptor/tree_index_llama3_id"
    os.makedirs(save_dir, exist_ok=True)

    for index, row in tqdm(df_train.iterrows(), total=df_train.shape[0], desc="Processing rows"):
        save_path = os.path.join(save_dir, f"{row['document']['id']}.pkl")
        if os.path.exists(save_path) or row['document']['file_size'] > 140000:
            continue

        RAC = RetrievalAugmentationConfig(
            summarization_model=GroqSummarizationModel(),
            qa_model=GroqQAModelV2(),
            embedding_model=SBertEmbeddingModel()
        )

        RA = RetrievalAugmentation(config=RAC)
        RA.tree_builder.summarization_model = GroqSummarizationModel()

        document = row['document']

        document_final = f"""
        Document:
        =========
        {document['text']}xxx
        """

        RA.add_documents(document_final)
        res = RA.answer_question(question="What is the document about?")

        RA.save(save_path)
        print(f"Saved tree to {save_path}")


def load_df_base_id():
    df_train = pd.read_pickle('narrativeqa_data.pkl')

    save_dir = "./raptor/tree_index_llama3_id"

    if not os.path.exists(save_dir):
        logger.error(f"Save directory {save_dir} does not exist.")
        return pd.DataFrame()

    def file_exists(row):
        file_path = os.path.join(save_dir, f"{row['document']['id']}.pkl")
        return os.path.exists(file_path)

    df_filtered = df_train[df_train.apply(file_exists, axis=1)]

    return df_filtered


def save_trees_raptor(start_index=412):
    df = pd.read_pickle('narrativeqa_data.pkl')

    document_final = 'Documents:'
    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="QA rows"):
        if index + 1 < start_index:
            continue

        RAC = RetrievalAugmentationConfig(summarization_model=GroqSummarizationModel(), qa_model=GroqQAModelV2(),
                                          embedding_model=SBertEmbeddingModel())

        RA = RetrievalAugmentation(config=RAC)
        RA.tree_builder.summarization_model = GroqSummarizationModel()

        question = row['question']
        answer = row['answer']
        document = row['document']
        document_final = 'Documents: ' + document['text']

        RA.add_documents(document_final)

        SAVE_PATH = f"/home/wang/Downloads/auto_tuning4rag/raptor/tree_index_llama3/{index + 1}.pkl"
        os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
        RA.save(SAVE_PATH)
        print(SAVE_PATH)


def evaluate_model_raptor(filepath, logger):
    topk_rouge_scores = {"rouge1": [], "rouge2": [], "rougeL": []}
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

    df = pd.read_csv(filepath)
    df['nodes_ranking'] = df['nodes_ranking'].apply(ast.literal_eval)

    selector = NodeSelector()

    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="QA rows"):
        question = row['question']
        answer = row['answer']
        nodes = row['nodes_ranking']
        formatted_sources = "\n".join([selector.get_formatted_sources_without_question([item]) for item in nodes])
        RA = RetrievalAugmentation()
        RA.add_documents(formatted_sources)
        raptor_answer = RA.answer_question(question=question)
        rouge_score_base = scorer.score(answer, raptor_answer)
        for rouge_metric in topk_rouge_scores.keys():
            if rouge_score_base[rouge_metric] != 1:
                topk_rouge_scores[rouge_metric].append(rouge_score_base[rouge_metric].fmeasure)

        logger.info(f'Best choice base score: {rouge_score_base}')

    average_best_choice_base = {k: mean(v) for k, v in topk_rouge_scores.items()}
    logger.info(f'Average Raptor retrieval Rouge-1 score: {average_best_choice_base["rouge1"]}')
    logger.info(f'Average Raptor retrieval Rouge-2 score: {average_best_choice_base["rouge2"]}')
    logger.info(f'Average Raptor retrieval Rouge-L score: {average_best_choice_base["rougeL"]}')
