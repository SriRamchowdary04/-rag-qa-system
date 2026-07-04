"""
answerer.py
-----------
This is the final piece: the "wise friend" (an AI model, running on Groq)
who reads the best cards the Librarian found, and then answers your
question using ONLY what's written on those cards -- not by making
things up.

We build a prompt that basically says:
  "Here are some notes. Please answer the question using ONLY these notes.
   If the notes don't have the answer, say you don't know."

This "don't make things up" instruction is really important in RAG systems.
It's what keeps the AI honest and grounded in real information instead of
guessing (this guessing problem is called "hallucination").

We use Groq here because it has a genuinely free, no-credit-card tier.
Groq doesn't train its own models -- it runs OPEN models (like Meta's
Llama) on very fast custom chips. So "Groq" is the company/service,
and "llama-3.3-70b-versatile" is the actual AI model doing the thinking.
"""

import os
from groq import Groq

MODEL_NAME = "llama-3.3-70b-versatile"


def build_prompt(question: str, retrieved_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(retrieved_chunks)
    prompt = f"""You are a helpful assistant. Answer the question using ONLY the
context below. If the answer is not contained in the context, say
"I don't know based on the provided documents."

Context:
{context}

Question: {question}

Answer:"""
    return prompt


def ask_llm(question: str, retrieved_chunks: list[str]) -> str:
    client = Groq()  # reads GROQ_API_KEY from environment

    prompt = build_prompt(question, retrieved_chunks)

    response = client.chat.completions.create(
        model=MODEL_NAME,
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )

    return response.choices[0].message.content


if __name__ == "__main__":
    # Quick manual test (requires GROQ_API_KEY to be set)
    fake_chunks = [
        "Jupiter is the fifth planet and the largest planet in the Solar System."
    ]
    question = "What is the largest planet?"

    if os.environ.get("GROQ_API_KEY"):
        answer = ask_llm(question, fake_chunks)
        print("Answer:", answer)
    else:
        print("Set GROQ_API_KEY environment variable to test this file directly.")
