import json
from pathlib import Path
import pandas as pd


# Paths
ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"

RESPONSE_FILE = DATASET / "response.jsonl"
SOURCE_FILE = DATASET / "source_info.jsonl"

OUTPUT_DIR = ROOT / "statistics"
OUTPUT_DIR.mkdir(exist_ok=True)


# JSON File are read here
def read_jsonl(file_path):
    records = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Error in {file_path} at line {line_number}: {e}")
                raise

    return records


print("Reading RAGTruth dataset...")

responses = read_jsonl(RESPONSE_FILE)
sources = read_jsonl(SOURCE_FILE)

print(f"Responses loaded: {len(responses)}")
print(f"Source records loaded: {len(sources)}")


# Source index info is here
source_by_id = {
    str(source["source_id"]): source
    for source in sources
}


# source + response info combined
rows = []

missing_sources = 0

for response in responses:

    source_id = str(response["source_id"])

    if source_id not in source_by_id:
        missing_sources += 1
        continue

    source = source_by_id[source_id]

    # labels contains the annotated hallucination spans
    labels = response.get("labels") or []

    rows.append({
        "source_id": source_id,
        "model": response["model"],
        "task_type": source["task_type"],
        "source": source["source"],

        # At least one hallucination annotation
        "hallucination_response": len(labels) > 0,

        # Number of hallucination spans in this response
        "hallucination_spans": len(labels)
    })


if missing_sources > 0:
    print(f"WARNING: {missing_sources} responses had no matching source_id.")


df = pd.DataFrame(rows)


# task names are converted here
def task_name(row):

    if row["task_type"] == "Summary":

        if row["source"] == "CNN/DM":
            return "Summarization (CNN/DM)"

        elif row["source"] == "Recent News":
            return "Summarization (Recent News)"

        else:
            return f"Summarization ({row['source']})"

    elif row["task_type"] == "QA":
        return "Question Answering"

    elif row["task_type"] == "Data2txt":
        return "Data-to-text"

    else:
        return row["task_type"]


df["task"] = df.apply(task_name, axis=1)


# STATISTICS
task_stats = (
    df.groupby("task")
      .agg(
          Instances=("source_id", "nunique"),
          Responses=("source_id", "size"),
          Hallucination_Responses=("hallucination_response", "sum"),
          Hallucination_Spans=("hallucination_spans", "sum")
      )
      .reset_index()
)

task_order = [
    "Summarization (CNN/DM)",
    "Summarization (Recent News)",
    "Question Answering",
    "Data-to-text"
]

task_stats["_order"] = task_stats["task"].apply(
    lambda x: task_order.index(x)
    if x in task_order
    else 999
)

task_stats = (
    task_stats
    .sort_values("_order")
    .drop(columns="_order")
)


# Overall Statistics
overall = pd.DataFrame([{
    "task": "Overall",
    "Instances": df["source_id"].nunique(),
    "Responses": len(df),
    "Hallucination_Responses": df["hallucination_response"].sum(),
    "Hallucination_Spans": df["hallucination_spans"].sum()
}])

task_stats = pd.concat(
    [task_stats, overall],
    ignore_index=True
)


# Statistics by LLMs
model_stats = (
    df.groupby("model")
      .agg(
          Hallucination_Responses=("hallucination_response", "sum"),
          Hallucination_Spans=("hallucination_spans", "sum")
      )
      .reset_index()
)



model_order = [
    "gpt-3.5-turbo-0613",
    "gpt-4-0613",
    "llama-2-7b-chat",
    "llama-2-13b-chat",
    "llama-2-70b-chat",
    "mistral-7b-instruct"
]

model_stats["_order"] = model_stats["model"].apply(
    lambda x: model_order.index(x)
    if x in model_order
    else 999
)

model_stats = (
    model_stats
    .sort_values("_order")
    .drop(columns="_order")
)


# Results
print("\n")
print("=" * 80)
print("RAGTruth Descriptive Statistics — BY TASK")
print("=" * 80)

print(task_stats.to_string(index=False))


print("\n")
print("=" * 80)
print("RAGTruth Descriptive Statistics — BY LLM MODEL")
print("=" * 80)

print(model_stats.to_string(index=False))


# Saving csv files here
task_stats.to_csv(
    OUTPUT_DIR / "ragtruth_by_task.csv",
    index=False
)

model_stats.to_csv(
    OUTPUT_DIR / "ragtruth_by_model.csv",
    index=False
)


# Excel here
excel_file = OUTPUT_DIR / "RAGTruth_Descriptive_Statistics.xlsx"

with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:

    task_stats.to_excel(
        writer,
        sheet_name="By Task",
        index=False
    )

    model_stats.to_excel(
        writer,
        sheet_name="By LLM",
        index=False
    )

# Basic validation checks
print("\n")
print("=" * 80)
print("VALIDATION")
print("=" * 80)

expected_total_instances = 2965
expected_total_responses = 17790
expected_total_hallucination_responses = 7664
expected_total_hallucination_spans = 14289

actual_overall = task_stats[
    task_stats["task"] == "Overall"
].iloc[0]


checks = {
    "Instances": (
        actual_overall["Instances"],
        expected_total_instances
    ),
    "Responses": (
        actual_overall["Responses"],
        expected_total_responses
    ),
    "Hallucination Responses": (
        actual_overall["Hallucination_Responses"],
        expected_total_hallucination_responses
    ),
    "Hallucination Spans": (
        actual_overall["Hallucination_Spans"],
        expected_total_hallucination_spans
    )
}


for name, (actual, expected) in checks.items():

    if actual == expected:
        print(f"✓ {name}: {actual} — MATCH")

    else:
        print(
            f"✗ {name}: calculated={actual}, "
            f"expected={expected} — MISMATCH"
        )



print("\n")
print("Statistics generated successfully.")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Excel file: {excel_file}")