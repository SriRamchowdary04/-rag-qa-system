"""
librarian.py
------------
The Librarian's job:
  1. Walk into the `documents/` folder.
  2. Read every book (text/pdf file) inside it.
  3. Cut each book into small cards (using chunker.py).
  4. Remember which card came from which book.
  5. Hand all the cards to the FingerprintMaker so they can be searched later.

Think of the Librarian as the person who organizes a giant card catalog.
"""

import os
from pypdf import PdfReader
from chunker import chunk_text
from fingerprints import FingerprintMaker


def read_txt(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def read_pdf(filepath: str) -> str:
    reader = PdfReader(filepath)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


class Librarian:
    def __init__(self, documents_folder: str):
        self.documents_folder = documents_folder
        self.cards = []           # the actual text of every chunk
        self.card_sources = []    # which file each chunk came from
        self.fingerprint_maker = FingerprintMaker()

    def load_and_index(self):
        """Read every file, cut it into chunks, and build fingerprints for all of them."""
        files = os.listdir(self.documents_folder)
        if not files:
            raise ValueError(f"No files found in {self.documents_folder}")

        for filename in files:
            filepath = os.path.join(self.documents_folder, filename)

            if filename.lower().endswith(".txt"):
                text = read_txt(filepath)
            elif filename.lower().endswith(".pdf"):
                text = read_pdf(filepath)
            else:
                continue  # skip files we don't know how to read

            chunks = chunk_text(text, chunk_size=120, overlap=20)

            for chunk in chunks:
                self.cards.append(chunk)
                self.card_sources.append(filename)

        print(f"Loaded {len(files)} file(s), cut into {len(self.cards)} chunks total.")

        # Now teach the fingerprint maker about all our cards at once
        self.fingerprint_maker.fit(self.cards)

    def search(self, question: str, top_k: int = 3):
        """
        Find the top_k cards most related to the question.
        Returns a list of (chunk_text, source_filename, similarity_score).
        """
        query_fp = self.fingerprint_maker.fingerprint_query(question)
        from sklearn.metrics.pairwise import cosine_similarity
        similarities = cosine_similarity(query_fp, self.fingerprint_maker.chunk_fingerprints)[0]

        # Bundle each card with its source and score
        bundled = list(zip(self.cards, self.card_sources, similarities))
        bundled.sort(key=lambda item: item[2], reverse=True)

        return bundled[:top_k]


if __name__ == "__main__":
    lib = Librarian("documents")
    lib.load_and_index()

    question = "What is the largest planet?"
    results = lib.search(question, top_k=3)

    print(f"\nQuestion: {question}\n")
    for chunk, source, score in results:
        print(f"[{source}] score={score:.3f}")
        print(chunk[:150] + "...\n")
