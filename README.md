# Mini RAG (Retrieval-Augmented Generation) Q&A System

A small, from-scratch RAG pipeline that answers questions using only the
content of your own documents — with the AI grounded in real text instead
of guessing.

## How it works (pipeline)

```
documents/*.txt, *.pdf
        │
        ▼
   chunker.py        -> splits each document into overlapping ~120-word chunks
        │
        ▼
   fingerprints.py    -> turns each chunk into a TF-IDF vector ("fingerprint")
        │
        ▼
   librarian.py       -> loads all docs, builds chunks + fingerprints,
                          and searches for the most relevant chunks per question
        │
        ▼
   answerer.py        -> sends the top chunks + question to an LLM (via Groq,
                          free tier), instructed to answer ONLY from that context
        │
        ▼
   main.py            -> command-line interface tying it all together
```

## Which AI model answers the questions?

This project uses **Groq** (console.groq.com) to run the final answer step,
because it offers a genuinely free, no-credit-card tier (rate-limited, not
credit-limited). Groq doesn't train its own models — it runs open models
like Meta's Llama on very fast custom chips. The model used here is
`llama-3.3-70b-versatile`.

Swapping in a different provider (Anthropic's Claude, OpenAI's GPT, Google's
Gemini) only requires editing `answerer.py` — the retrieval pipeline
(chunking, fingerprinting, search) stays exactly the same. This is a nice
thing to point out in an interview: it shows the retrieval layer and the
generation layer are cleanly separated.

## Why TF-IDF instead of neural embeddings?

Neural sentence embeddings (e.g. `sentence-transformers`) understand
*meaning* (they know "car" and "automobile" are related) and generally
give better retrieval quality. TF-IDF only matches literal words, but it
is fast, free, has zero downloads, and is a great way to understand the
core concept of "turn text into comparable numbers" before leveling up.

**Suggested improvement / talking point for interviews:** swap
`fingerprints.py` to use `sentence-transformers` embeddings + cosine
similarity, or plug in a real vector database like ChromaDB for
persistence and faster search at scale.

## Setup

```bash
pip install pypdf groq scikit-learn
export GROQ_API_KEY=your_key_here
```

Get a free Groq API key at console.groq.com — sign up with email/Google/GitHub,
no credit card required.

## Run it

```bash
python3 main.py
```

Then type any question about the sample documents, e.g.:
- "What is the largest planet?"
- "How many bones does an adult have?"
- "Why is Venus so hot?"

## Add your own documents

Drop `.txt` or `.pdf` files into the `documents/` folder and rerun
`main.py`. No code changes needed.

## Project structure

```
rag_project/
├── documents/          # your source documents (.txt, .pdf)
├── chunker.py           # splits text into overlapping chunks
├── fingerprints.py       # TF-IDF vectorization + similarity search
├── librarian.py          # loads docs, builds index, handles retrieval
├── answerer.py           # prompts an LLM (via Groq) with retrieved context
├── main.py               # CLI entry point
└── README.md
```

## Possible extensions (great for a resume "future work" line)

- Swap TF-IDF for neural embeddings (sentence-transformers) for
  meaning-based retrieval instead of keyword matching
- Use ChromaDB for persistent, scalable vector storage
- Add a Streamlit web UI (upload files + chat interface)
- Add an evaluation set of Q&A pairs to measure retrieval accuracy
- Add conversation memory for multi-turn follow-up questions
- Add source-highlighting so users can see exactly which sentence
  the answer came from
