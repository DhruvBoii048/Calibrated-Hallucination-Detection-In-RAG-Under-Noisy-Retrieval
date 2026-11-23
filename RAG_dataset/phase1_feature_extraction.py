"""
Phase 1: Feature Extraction & Baseline Evaluation
Project:
    Calibrated Hallucination Detection in RAG Under Noisy Retrieval

Dataset:
    RAGTruth QA Benchmark

Models:
    - Qwen/Qwen2.5-1.5B-Instruct
    - BAAI/bge-small-en-v1.5
    - cross-encoder/nli-deberta-v3-base

Features:
    1. Mean conditional token log-probability
    2. BGE embedding distance
    3. DeBERTa NLI entailment probability

Ground Truth:
    RAGTruth hallucination annotations

Noise:
    0.00 = clean retrieval context
    0.25 = 25% context corruption using distractor contexts
    0.50 = 50% context corruption using distractor contexts

IMPORTANT:
    This script computes features from the real RAGTruth dataset.
    It does NOT generate synthetic/random feature values.
"""

import os
import re
import json
import random
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)

from sentence_transformers import SentenceTransformer


# Config
SEED = 42

QWEN_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
BGE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

# Default dataset locations.
# CHANGE THESE IF YOUR FILES ARE IN ANOTHER DIRECTORY.
DEFAULT_RESPONSE_FILE = "./dataset/response.jsonl"
DEFAULT_SOURCE_FILE = "./dataset/source_info.jsonl"

DEFAULT_OUTPUT_DIR = "./outputs"

NOISE_LEVELS = [0.0, 0.25, 0.50]


# Reproducibility
def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Device
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


# Loading jsonl files here
def load_jsonl(path):
    """
    Load a JSONL file into a list of dictionaries.
    """

    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):

            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as e:
                print(
                    f"Warning: Could not parse line {line_number} "
                    f"in {path}: {e}"
                )

    return records

# extracts qa fields
def extract_qa_fields(source_record):
    """
    Extract question and context from a RAGTruth QA source record.

    RAGTruth QA source_info may contain structured data such as:

        {
            "question": "...",
            "passages": [...]
        }

    This function converts that structured representation
    into plain strings suitable for BGE and NLI models.
    """

    source_info = source_record.get("source_info", "")
    prompt = source_record.get("prompt", "")

    question = ""
    context = ""

    # Case 1: source_info is a dictionary
    if isinstance(source_info, dict):

        # Question
        question = source_info.get(
            "question",
            prompt
        )

        # Passages / retrieved context
        passages = source_info.get(
            "passages",
            []
        )

        if isinstance(passages, list):

            context_parts = []

            for passage in passages:

                if isinstance(passage, str):
                    context_parts.append(passage)

                elif isinstance(passage, dict):

                    # Try common text fields
                    passage_text = (
                        passage.get("text")
                        or passage.get("content")
                        or passage.get("passage")
                        or passage.get("source")
                        or ""
                    )

                    if passage_text:
                        context_parts.append(
                            str(passage_text)
                        )

                else:
                    context_parts.append(
                        str(passage)
                    )

            context = "\n\n".join(
                context_parts
            )

        elif isinstance(passages, str):

            context = passages

        # Fallback if passages aren't present
        if not context:

            for key in [
                "context",
                "text",
                "content",
                "source",
            ]:

                value = source_info.get(key)

                if isinstance(value, str) and value.strip():
                    context = value
                    break

    # Case 2: source_info is already a string
    elif isinstance(source_info, str):

        context = source_info

        question = prompt

    # everythong back to string
    question = str(
        question if question is not None else ""
    )

    context = str(
        context if context is not None else ""
    )

    return question, context

# RAGTRUTH DATA PREPARATION
def prepare_ragtruth_qa(response_file, source_file):
    """
    Load RAGTruth response.jsonl and source_info.jsonl.

    Join:
        response.source_id -> source_info.source_id

    Keep only QA records.

    Ground truth:
        len(labels) > 0 -> hallucination
        len(labels) == 0 -> non-hallucination
    """

    print("\nLoading RAGTruth files...")

    responses = load_jsonl(response_file)
    sources = load_jsonl(source_file)

    print(f"Loaded responses: {len(responses)}")
    print(f"Loaded source records: {len(sources)}")

    # Creating source lookup
    source_lookup = {}

    for source in sources:

        source_id = source.get("source_id")

        if source_id is not None:
            source_lookup[source_id] = source

    # Joining responses with source information
    records = []

    for response in responses:

        source_id = response.get("source_id")

        if source_id not in source_lookup:
            continue

        source_record = source_lookup[source_id]

        task_type = source_record.get("task_type")

        # Only use QA
        if task_type != "QA":
            continue

        prompt, context = extract_qa_fields(source_record)

        generated_response = response.get("response", "")

        # Make sure the generated response is also a string
        if isinstance(generated_response, dict):
            generated_response = json.dumps(generated_response, ensure_ascii=False)

        generated_response = str(generated_response)

        labels = response.get("labels", [])

        if not isinstance(labels, list):
            labels = []

        # RAGTruth ground truth
        is_hallucination = int(len(labels) > 0)

        records.append(
            {
                "response_id": response.get("id"),
                "source_id": source_id,
                "model": response.get("model"),
                "temperature": response.get("temperature"),
                "split": response.get("split"),
                "quality": response.get("quality"),
                "prompt": prompt,
                "context": context,
                "response": generated_response,
                "labels": labels,
                "hallucination_spans": len(labels),
                "is_hallucination": is_hallucination,
            }
        )

    df = pd.DataFrame(records)

    if df.empty:
        raise RuntimeError(
            "No QA records were found. Check the dataset paths "
            "and the task_type field in source_info.jsonl."
        )

    print("\nRAGTruth QA dataset prepared")
    print("-" * 50)

    print(f"QA responses: {len(df)}")
    print(f"Unique QA instances: {df['source_id'].nunique()}")
    print(
        f"Hallucination responses: "
        f"{df['is_hallucination'].sum()}"
    )
    print(
        f"Non-hallucination responses: "
        f"{(df['is_hallucination'] == 0).sum()}"
    )
    print(
        f"Hallucination spans: "
        f"{df['hallucination_spans'].sum()}"
    )

    return df


# TEXT PROCESSING FOR RETRIEVAL NOISE
def split_into_sentences(text):
    """
    Simple sentence segmentation.

    This intentionally avoids requiring another NLP dependency.
    """

    if not text:
        return []

    text = re.sub(r"\s+", " ", str(text)).strip()

    if not text:
        return []

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    return sentences


def create_noisy_context(
    clean_context,
    distractor_contexts,
    noise_level,
    rng,
):
    """
    Create noisy retrieval context.

    0.00:
        Original context.

    0.25:
        Approximately 25% of context sentences are replaced
        by sentences from an unrelated QA context.

    0.50:
        Approximately 50% are replaced.

    The replacement material comes from other RAGTruth QA
    instances, creating an actual retrieval-noise condition.
    """

    if noise_level == 0.0:
        return clean_context

    clean_sentences = split_into_sentences(clean_context)

    if len(clean_sentences) == 0:
        return clean_context

    # Collect distractor sentences
    distractor_sentences = []

    for context in distractor_contexts:

        sentences = split_into_sentences(context)

        for sentence in sentences:
            if sentence.strip():
                distractor_sentences.append(sentence)

    if not distractor_sentences:
        return clean_context

    # Number of sentences to replace
    n_replace = max(
        1,
        int(round(len(clean_sentences) * noise_level))
    )

    n_replace = min(
        n_replace,
        len(clean_sentences)
    )

    replace_indices = rng.choice(
        len(clean_sentences),
        size=n_replace,
        replace=False
    )

    replace_indices = set(
        int(i) for i in replace_indices
    )

    new_context = []

    for i, sentence in enumerate(clean_sentences):

        if i in replace_indices:

            distractor = distractor_sentences[
                rng.integers(0, len(distractor_sentences))
            ]

            new_context.append(distractor)

        else:

            new_context.append(sentence)

    return " ".join(new_context)


# BGE EMBEDDING MODEL
class BGEFeatureExtractor:

    def __init__(self, model_name, device):

        print("\nLoading BGE embedding model...")
        print(model_name)

        self.model = SentenceTransformer(
            model_name,
            device=str(device)
        )

    def compute_distance(
        self,
        context,
        response,
    ):

        context = str(context)
        response = str(response)

        embeddings = self.model.encode(
            [context, response],
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        cosine_similarity = torch.dot(
            embeddings[0],
            embeddings[1]
        ).item()

        cosine_distance = 1.0 - cosine_similarity

        return float(cosine_distance)


# NLI MODEL
class NLIExtractor:

    def __init__(self, model_name, device):

        print("\nLoading NLI model...")
        print(model_name)

        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name
        )

        self.model.to(device)
        self.model.eval()

        self.entailment_index = self.find_entailment_index()

        print(
            f"Detected entailment class index: "
            f"{self.entailment_index}"
        )

    def find_entailment_index(self):

        id2label = self.model.config.id2label

        for idx, label in id2label.items():

            if "entail" in label.lower():
                return int(idx)

        raise RuntimeError(
            f"Could not find entailment class in "
            f"{id2label}"
        )

    def compute_entailment(
        self,
        context,
        response,
    ):

        inputs = self.tokenizer(
            text=context,
            text_pair=response,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():

            outputs = self.model(**inputs)

            probabilities = F.softmax(
                outputs.logits,
                dim=-1
            )

        entailment_probability = probabilities[
            0,
            self.entailment_index
        ].item()

        return float(entailment_probability)


# QWEN LOG-PROBABILITY MODEL
class QwenLogProbExtractor:

    def __init__(
        self,
        model_name,
        device,
    ):

        print("\nLoading Qwen model...")
        print(model_name)

        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        # 4-bit NF4 is intended for CUDA.
        if device.type == "cuda":

            try:

                from transformers import BitsAndBytesConfig

                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )

                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=quantization_config,
                    device_map="auto",
                    trust_remote_code=True,
                )

            except Exception as e:

                print(
                    "\nWARNING: 4-bit loading failed."
                )

                print(
                    f"Reason: {e}"
                )

                print(
                    "Trying normal model loading..."
                )

                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True,
                )

        else:

            print(
                "\nWARNING: CUDA is not available."
            )

            print(
                "Loading Qwen on CPU. This will be significantly slower."
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                trust_remote_code=True,
            )

            self.model.to(device)

        self.model.eval()

    def compute_mean_response_logprob(
        self,
        prompt,
        context,
        response,
    ):
        """
        Compute the average log-probability of the existing
        RAGTruth response conditioned on the prompt/context.

        The model is NOT generating a new answer.

        It is scoring the existing RAGTruth answer.
        """

        messages = [
            {
                "role": "system",
                "content": (
                    "Answer the user's question using only "
                    "the provided context."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\n"
                    f"Question:\n{prompt}"
                ),
            },
            {
                "role": "assistant",
                "content": response,
            },
        ]

        # Full conversation including the existing answer
        full_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        # Conversation up to assistant generation point
        prompt_messages = messages[:-1]

        prompt_text = self.tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        full_inputs = self.tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=4096,
        )

        prompt_inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=4096,
        )

        full_input_ids = full_inputs["input_ids"].to(
            self.model.device
        )

        attention_mask = full_inputs[
            "attention_mask"
        ].to(self.model.device)

        prompt_length = prompt_inputs[
            "input_ids"
        ].shape[1]

        # Prevent invalid cases
        if prompt_length >= full_input_ids.shape[1]:

            return float("nan")

        with torch.no_grad():

            outputs = self.model(
                input_ids=full_input_ids,
                attention_mask=attention_mask,
            )

            logits = outputs.logits

        # Shift for next-token prediction
        shift_logits = logits[:, :-1, :]
        shift_labels = full_input_ids[:, 1:]

        log_probs = F.log_softmax(
            shift_logits,
            dim=-1
        )

        token_log_probs = log_probs.gather(
            dim=-1,
            index=shift_labels.unsqueeze(-1)
        ).squeeze(-1)

        # ----------------------------------------------------
        # We only want tokens belonging to the response.
        #
        # token_log_probs index 0 corresponds to the token
        # prediction for full_input_ids token 1.
        # ----------------------------------------------------

        response_start = max(
            0,
            prompt_length - 1
        )

        response_log_probs = token_log_probs[
            0,
            response_start:
        ]

        if response_log_probs.numel() == 0:
            return float("nan")

        return float(
            response_log_probs.mean().item()
        )


# Feature exctraction
def extract_features(
    df,
    qwen_extractor,
    bge_extractor,
    nli_extractor,
    all_contexts,
    seed=42,
):
    """
    Compute all Phase 1 features for every response
    under every retrieval-noise condition.
    """

    rng = np.random.default_rng(seed)

    records = []

    # Precomputing distractor contexts
    distractor_contexts = list(
        dict.fromkeys(
            [
                context
                for context in all_contexts
                if isinstance(context, str)
                and context.strip()
            ]
        )
    )

    total = len(df) * len(NOISE_LEVELS)

    progress = tqdm(
        total=total,
        desc="Extracting features"
    )

    for row_index, row in df.iterrows():

        clean_context = row["context"]

        prompt = row["prompt"]

        response = row["response"]

        for noise_level in NOISE_LEVELS:

            # Generate noisy retrieval context
            noisy_context = create_noisy_context(
                clean_context=clean_context,
                distractor_contexts=distractor_contexts,
                noise_level=noise_level,
                rng=rng,
            )

            # Feature 1: Qwen mean response log probability
            try:

                mean_logprob = (
                    qwen_extractor.compute_mean_response_logprob(
                        prompt=prompt,
                        context=noisy_context,
                        response=response,
                    )
                )

            except Exception as e:

                print(
                    f"\nQwen error at row {row_index}: {e}"
                )

                mean_logprob = float("nan")

            # Feature 2: BGE embedding distance
            try:

                emb_distance = (
                    bge_extractor.compute_distance(
                        noisy_context,
                        response,
                    )
                )

            except Exception as e:

                print(
                    f"\nBGE error at row {row_index}: {e}"
                )

                emb_distance = float("nan")

            # Feature 3: NLI entailment
            try:

                nli_entailment = (
                    nli_extractor.compute_entailment(
                        noisy_context,
                        response,
                    )
                )

            except Exception as e:

                print(
                    f"\nNLI error at row {row_index}: {e}"
                )

                nli_entailment = float("nan")

            # Stores results
            records.append(
                {
                    "response_id": row["response_id"],
                    "source_id": row["source_id"],
                    "ragtruth_model": row["model"],
                    "temperature": row["temperature"],
                    "split": row["split"],
                    "quality": row["quality"],

                    "noise_level": noise_level,

                    "prompt": prompt,

                    "original_context": clean_context,

                    "noisy_context": noisy_context,

                    "response": response,

                    "hallucination_spans": row[
                        "hallucination_spans"
                    ],

                    # Ground truth from RAGTruth
                    "is_hallucination": row[
                        "is_hallucination"
                    ],

                    # Phase 1 features
                    "mean_logprob": mean_logprob,

                    "emb_distance": emb_distance,

                    "nli_entailment": nli_entailment,
                }
            )

            progress.update(1)

    progress.close()

    return pd.DataFrame(records)


# provides summary
def print_summary(df):

    print("\n")
    print("=" * 70)
    print("PHASE 1 FEATURE SUMMARY")
    print("=" * 70)

    print(
        f"\nTotal feature rows: {len(df)}"
    )

    print(
        f"Unique RAGTruth responses: "
        f"{df['response_id'].nunique()}"
    )

    print(
        f"Unique RAGTruth QA instances: "
        f"{df['source_id'].nunique()}"
    )

    print("\nRows by noise level:")

    print(
        df.groupby("noise_level")
        .size()
        .to_string()
    )

    print("\nMean features by noise level:")

    summary = (
        df.groupby("noise_level")[
            [
                "mean_logprob",
                "emb_distance",
                "nli_entailment",
                "is_hallucination",
            ]
        ]
        .mean()
    )

    print(summary)

    print("\nHallucination rate by noise level:")

    hallucination_rate = (
        df.groupby("noise_level")[
            "is_hallucination"
        ]
        .mean()
    )

    print(hallucination_rate)


# Saving results here
def save_results(df, output_dir):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    feature_file = (
        output_dir /
        "ragtruth_qa_phase1_features.csv"
    )

    summary_file = (
        output_dir /
        "ragtruth_qa_phase1_summary.csv"
    )

    df.to_csv(
        feature_file,
        index=False
    )

    summary = (
        df.groupby("noise_level")[
            [
                "mean_logprob",
                "emb_distance",
                "nli_entailment",
                "is_hallucination",
            ]
        ]
        .agg(
            [
                "count",
                "mean",
                "std",
                "min",
                "max",
            ]
        )
    )

    summary.to_csv(
        summary_file
    )

    print("\nResults saved:")
    print(feature_file)
    print(summary_file)

    return feature_file, summary_file



def main():

    parser = argparse.ArgumentParser(
        description=(
            "Phase 1 RAGTruth feature extraction "
            "under noisy retrieval."
        )
    )

    parser.add_argument(
        "--response-file",
        type=str,
        default=DEFAULT_RESPONSE_FILE,
        help="Path to response.jsonl",
    )

    parser.add_argument(
        "--source-file",
        type=str,
        default=DEFAULT_SOURCE_FILE,
        help="Path to source_info.jsonl",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory",
    )

    parser.add_argument(
        "--max-responses",
        type=int,
        default=None,
        help=(
            "Maximum number of QA responses to process. "
            "Useful for testing."
        ),
    )

    args = parser.parse_args()

    # Reproducibility
    set_seed(SEED)

    # Device (GPU)
    device = get_device()

    print("=" * 70)
    print(
        "PHASE 1: RAGTruth FEATURE EXTRACTION"
    )
    print("=" * 70)

    print(f"\nDevice: {device}")

    if device.type == "cuda":

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    # Checking if file exists or not
    response_file = Path(
        args.response_file
    )

    source_file = Path(
        args.source_file
    )

    if not response_file.exists():

        raise FileNotFoundError(
            f"response.jsonl not found: "
            f"{response_file}"
        )

    if not source_file.exists():

        raise FileNotFoundError(
            f"source_info.jsonl not found: "
            f"{source_file}"
        )

    # Loading actual RAGTruth Data
    df = prepare_ragtruth_qa(
        response_file=response_file,
        source_file=source_file,
    )

    print("\n" + "=" * 70)
    print("DATA SANITY CHECK")
    print("=" * 70)

    print("\nFirst prompt:")
    print(df.iloc[0]["prompt"])

    print("\nFirst context:")
    print(df.iloc[0]["context"][:1000])

    print("\nFirst response:")
    print(df.iloc[0]["response"][:1000])

    print("\nPython types:")

    print(
        "prompt:",
        type(df.iloc[0]["prompt"])
    )

    print(
       "context:",
        type(df.iloc[0]["context"])
    )

    print(
        "response:",
        type(df.iloc[0]["response"])
    )

    print("\n" + "=" * 70)

    # A small test run
    if args.max_responses is not None:

        df = df.head(
            args.max_responses
        ).copy()

        print(
            f"\nTEST MODE:"
            f" processing only {len(df)} responses."
        )

    # Model loading
    qwen_extractor = QwenLogProbExtractor(
        model_name=QWEN_MODEL_NAME,
        device=device,
    )

    bge_extractor = BGEFeatureExtractor(
        model_name=BGE_MODEL_NAME,
        device=device,
    )

    nli_extractor = NLIExtractor(
        model_name=NLI_MODEL_NAME,
        device=device,
    )

    # Feature extraction
    feature_df = extract_features(
        df=df,
        qwen_extractor=qwen_extractor,
        bge_extractor=bge_extractor,
        nli_extractor=nli_extractor,
        all_contexts=df["context"].tolist(),
        seed=SEED,
    )

    # Summary
    print_summary(
        feature_df
    )

    # Results saving
    save_results(
        df=feature_df,
        output_dir=args.output_dir,
    )

    print("\n")
    print("=" * 70)
    print("PHASE 1 COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()