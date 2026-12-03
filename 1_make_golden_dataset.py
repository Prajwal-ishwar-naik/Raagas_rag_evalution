"""My script to auto-generate a golden Q&A dataset from knowledge_base.txt using Ragas."""
import json, os, sys
from pathlib import Path

# Python 3.14 fix: ragas triggers nest_asyncio on import, which breaks asyncio timeouts
if sys.version_info >= (3, 14):
    import nest_asyncio
    nest_asyncio.apply = lambda *a, **kw: None

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.run_config import RunConfig
from ragas.testset import TestsetGenerator
from rich import print as rprint

# Load my GROQ_API_KEY from the .env file
load_dotenv()

# Delete any old golden_dataset.json so I always start fresh
out_file = Path("golden_dataset.json")
if out_file.exists():
    out_file.unlink()

# Read the handbook and split it into ~700-char chunks (Ragas needs >100 tokens per doc)
raw_text = Path("knowledge_base.txt").read_text(encoding="utf-8")
splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=0, separators=["\n\n", "\n"])

# Wrap each chunk as a LangChain Document with filename metadata (required by Ragas)
docs = [
    Document(page_content=chunk.strip(), metadata={"filename": "knowledge_base.txt", "source": "knowledge_base.txt"})
    for chunk in splitter.split_text(raw_text) if chunk.strip()
]

# Set up Groq LLM (with retries) and local HuggingFace embeddings for Ragas
generator_llm = LangchainLLMWrapper(
    ChatGroq(model=os.getenv("GROQ_JUDGE_MODEL", "llama-3.3-70b-versatile"), api_key=os.environ["GROQ_API_KEY"], temperature=0, max_retries=5)
)
generator_embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5"))

# Create the Ragas testset generator
generator = TestsetGenerator(llm=generator_llm, embedding_model=generator_embeddings)

# Build the knowledge graph and generate 4 synthetic Q&A pairs (1 worker so Groq doesn't rate-limit)
testset = generator.generate_with_langchain_docs(
    docs,
    testset_size=4,
    run_config=RunConfig(max_workers=1, timeout=180, max_retries=5, max_wait=60),
)

# Convert the Ragas table to a simple list of dicts for my RAG script
df = testset.to_pandas()
golden_dataset = [
    {
        "question": str(row["user_input"]),
        "ground_truth": str(row["reference"]),
        "reference_contexts": list(row["reference_contexts"]) if row["reference_contexts"] is not None else [],
        "synthesizer_name": str(row.get("synthesizer_name", "unknown")),
    }
    for _, row in df.iterrows()
]

# Add one out-of-scope question manually to make sure my RAG knows when to say "not mentioned"
golden_dataset.append({
    "question": "What is NovaTech's free lunch menu?",
    "ground_truth": "The document does not mention this.",
    "reference_contexts": [],
    "synthesizer_name": "manual_out_of_scope",
})

# Save everything to golden_dataset.json and print it out to double-check
out_file.write_text(json.dumps(golden_dataset, indent=2))
rprint(f"[bold green]Saved {len(golden_dataset)} questions (from {len(docs)} doc chunks) to golden_dataset.json:[/bold green]")
for i, item in enumerate(golden_dataset, 1):
    rprint(f"\n[bold cyan]Q{i} [{item['synthesizer_name']}]:[/bold cyan] {item['question']}\n[green]Ground Truth:[/green] {item['ground_truth']}")
