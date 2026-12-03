# My RAG and Ragas Testing Notes

I built this project to test how a RAG system works and how Ragas scores it, using only free tools (no OpenAI key needed).

## Quick definitions

- RAG: A way for an AI to look up facts from my own text file before answering, instead of guessing.
- Embeddings: Turning sentences into numbers so the computer can match similar meanings.
- Vector DB (ChromaDB): A small database that stores those numbers and finds the closest paragraphs for a question.
- Golden Dataset: A set of test questions with known right answers used to check how well my AI did.
- Groq: Free fast AI API I used for generating answers and judging them.

## How my workflow runs

1. knowledge_base.txt
   My short company rules file (leave, WFH, timings, laptop stipend, reimbursements, security).

2. 1_make_golden_dataset.py
   Reads knowledge_base.txt, splits it into chunks, and uses Ragas TestsetGenerator to create 4 Q&A pairs automatically. I also added 1 fake question ("What is NovaTech's free lunch menu?") to see if the AI admits it is not in the file. Saves everything to golden_dataset.json.

3. 2_rag_and_evaluate.py
   Loads knowledge_base.txt into ChromaDB, runs all 5 questions from golden_dataset.json through the AI, prints the retrieved chunks vs AI answer vs ground truth, scores everything with Ragas, and saves ragas_report.csv.

## What the 5 Ragas scores mean (0 to 1, higher is better)

- Factual Correctness: Did the AI answer match the right answer?
- Faithfulness: Did the AI stick to the retrieved text without making things up?
- Response Relevancy: Did the AI actually answer the question I asked?
- Context Precision: Did ChromaDB put the best matching paragraph at the top?
- Context Recall: Did ChromaDB find all the facts needed for the right answer?

## How to run it

```bash
source venv/bin/activate
python 1_make_golden_dataset.py
python 2_rag_and_evaluate.py
```

(Make sure .env has your GROQ_API_KEY from .env.example first.)
