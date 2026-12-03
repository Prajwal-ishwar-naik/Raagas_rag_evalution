"""My script to run the RAG pipeline on golden_dataset.json and score it with Ragas."""
import json, math, os, sys
from pathlib import Path

# Python 3.14 fix: ragas triggers nest_asyncio on import, which breaks asyncio timeouts
if sys.version_info >= (3, 14):
    import nest_asyncio
    nest_asyncio.apply = lambda *a, **kw: None

import chromadb
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    FactualCorrectness, Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy
)
from ragas.run_config import RunConfig
from rich.console import Console
from rich.table import Table

# Load my API key from .env and set up Rich for nice terminal output
load_dotenv()
console = Console()
api_key = os.environ["GROQ_API_KEY"]

# Split knowledge_base.txt into paragraphs and load the free local embedding model
paragraphs = [p.strip() for p in Path("knowledge_base.txt").read_text().split("\n\n") if p.strip()]
hf_embed = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

# Create an in-memory ChromaDB collection and store all paragraph embeddings
db = chromadb.Client().create_collection(name="novatech_rules")
db.add(
    ids=[f"p{i}" for i in range(len(paragraphs))],
    documents=paragraphs,
    embeddings=hf_embed.embed_documents(paragraphs),
)

# Load my 5 golden questions and set up Groq to generate the RAG answers
golden = json.loads(Path("golden_dataset.json").read_text())
rag_llm = ChatGroq(model=os.getenv("GROQ_GEN_MODEL", "llama-3.1-8b-instant"), api_key=api_key, temperature=0)
samples = []

# Loop through each question: retrieve top 2 chunks from Chroma, then ask Groq to answer
for i, item in enumerate(golden, 1):
    q, ref = item["question"], item["ground_truth"]

    # Turn the question into a vector and grab the 2 closest paragraphs
    chunks = db.query(query_embeddings=[hf_embed.embed_query(q)], n_results=2)["documents"][0]

    # Strict prompt so the LLM sticks to the retrieved chunks and refuses out-of-scope questions
    prompt = (
        "Answer using ONLY the context below. If the context does not mention it, "
        'say: "The document does not mention this."\n\n'
        f"Context:\n{chr(10).join(chunks)}\n\nQuestion: {q}"
    )
    ans = rag_llm.invoke(prompt).content.strip()

    # Save the question, retrieved chunks, LLM answer, and ground truth for Ragas to grade
    samples.append(SingleTurnSample(user_input=q, retrieved_contexts=chunks, response=ans, reference=ref))

    # Print everything side-by-side so I can see what Chroma retrieved vs what the LLM said
    console.print(f"\n[bold cyan]--- Q{i}: {q} ---[/bold cyan]")
    console.print(f"[blue]VectorDB Chunks:[/blue] {' | '.join(chunks)}")
    console.print(f"[yellow]LLM Answer:[/yellow]      {ans}")
    console.print(f"[green]Ground Truth:[/green]    {ref}")

# Set up the stronger Groq model as the Ragas judge (1 worker at a time to avoid 429 errors)
judge_llm = LangchainLLMWrapper(ChatGroq(
    model=os.getenv("GROQ_JUDGE_MODEL", "llama-3.3-70b-versatile"), api_key=api_key, temperature=0, max_retries=5
))
run_cfg = RunConfig(max_workers=1, timeout=180, max_retries=5, max_wait=60)

# Pick the 5 Ragas metrics: correctness, hallucination check, relevancy, ranking, and recall
metrics = [FactualCorrectness(), Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithReference(), LLMContextRecall()]

# Run Ragas evaluation across all 5 samples
result = evaluate(
    dataset=EvaluationDataset(samples=samples), metrics=metrics,
    llm=judge_llm, embeddings=LangchainEmbeddingsWrapper(hf_embed), run_config=run_cfg,
)

# Export the full results table to CSV
df = result.to_pandas()
df.to_csv("ragas_report.csv", index=False)

# Grab whichever metric columns Ragas returned so we can display them cleanly
metric_cols = [c for c in ["factual_correctness(mode=f1)", "factual_correctness", "faithfulness",
               "answer_relevancy", "llm_context_precision_with_reference", "context_recall"] if c in df.columns]

# Build and print the Rich table in the terminal (handling any NaN values safely as N/A)
table = Table(title="\nRagas Evaluation Report", show_lines=True)
table.add_column("Question", style="bold white", max_width=38)
for col in metric_cols:
    table.add_column(col.replace("llm_context_precision_with_reference", "ctx_precision").replace("(mode=f1)", ""), justify="center")

for idx, row in df.iterrows():
    scores = [f"{row[c]:.2f}" if isinstance(row[c], (int, float)) and not math.isnan(row[c]) else "N/A" for c in metric_cols]
    table.add_row(row["user_input"][:60], *scores)

console.print(table)
console.print("[bold green]Saved full report to ragas_report.csv[/bold green]")
