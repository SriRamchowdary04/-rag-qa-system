"""
main.py
-------
This is the "front door" of our project. Run this file, ask a question,
and it will:

  1. Ask the Librarian to load and organize all documents (chunk + fingerprint).
  2. Ask the Librarian to find the best matching cards for your question.
  3. Hand those cards to the AI model (the wise friend) to write a real answer.
  4. Show you the answer AND which document/cards it came from
     (so you can double check it, just like a citation in a school essay).
"""

import os
from librarian import Librarian
from answerer import ask_llm


def main():
    print("=" * 60)
    print("Mini RAG System — ask questions about your documents")
    print("=" * 60)

    # Step 1: Load and organize documents (only needs to happen once per run)
    lib = Librarian("documents")
    lib.load_and_index()

    if not os.environ.get("GROQ_API_KEY"):
        print("\n[!] GROQ_API_KEY is not set. Set it before asking questions:")
        print("    export GROQ_API_KEY=your_key_here")
        return

    print("\nType a question and press Enter. Type 'quit' to exit.\n")

    while True:
        question = input("Your question: ").strip()
        if question.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        if not question:
            continue

        # Step 2: Find the best matching cards
        results = lib.search(question, top_k=3)
        retrieved_chunks = [chunk for chunk, source, score in results]

        # Step 3: Ask the AI model (via Groq) to answer using only those cards
        answer = ask_llm(question, retrieved_chunks)

        # Step 4: Show the answer and where it came from
        print(f"\nAnswer: {answer}\n")
        print("Sources used:")
        for chunk, source, score in results:
            print(f"  - {source} (similarity: {score:.3f})")
        print()


if __name__ == "__main__":
    main()
