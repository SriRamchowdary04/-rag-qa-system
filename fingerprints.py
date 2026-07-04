"""
fingerprints.py
---------------
Every chunk of text gets turned into a "fingerprint" -- a list of numbers
that describes what the text is ABOUT. Chunks about similar topics end up
with similar-looking fingerprints.

We use a classic, lightweight method called TF-IDF (Term Frequency -
Inverse Document Frequency). Don't worry about the fancy name. Here's the
kid version:

  - If a word shows up A LOT in one chunk, but rarely everywhere else,
    that word is probably IMPORTANT and special to that chunk.
    Example: the word "Jupiter" is rare overall, so seeing it a lot in one
    chunk tells us "this chunk is really about Jupiter!"

  - If a word shows up EVERYWHERE (like "the", "is", "a"), it's not
    special, so it barely counts.

TF-IDF turns each chunk into a big list of numbers (one number per word in
our vocabulary), where important/unique words get bigger numbers.

Note: In bigger, fancier projects, people use AI models (like
sentence-transformers) to make fingerprints, because they understand
MEANING, not just word-matching (e.g. they know "car" and "automobile" are
similar). TF-IDF doesn't know that -- it only matches words that literally
appear. But it's fast, free, needs no downloads, and is a great way to
learn the concept before leveling up to the fancier method.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class FingerprintMaker:
    def __init__(self):
        # This tool will learn our vocabulary and turn text into number lists.
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.chunk_fingerprints = None  # will hold fingerprints for all chunks

    def fit(self, chunks: list[str]):
        """
        Look at ALL the chunks first, learn the vocabulary,
        and turn every chunk into a fingerprint (a row of numbers).
        """
        self.chunk_fingerprints = self.vectorizer.fit_transform(chunks)
        return self.chunk_fingerprints

    def fingerprint_query(self, query: str):
        """
        Turn a NEW piece of text (like a question) into a fingerprint,
        using the SAME vocabulary we learned before.
        """
        return self.vectorizer.transform([query])

    def most_similar(self, query: str, chunks: list[str], top_k: int = 3):
        """
        Compare the question's fingerprint to every chunk's fingerprint,
        and return the top_k chunks that look most alike.
        """
        query_fp = self.fingerprint_query(query)
        similarities = cosine_similarity(query_fp, self.chunk_fingerprints)[0]

        # Pair up each chunk with its similarity score, then sort best-first
        ranked = sorted(
            zip(chunks, similarities), key=lambda pair: pair[1], reverse=True
        )
        return ranked[:top_k]


if __name__ == "__main__":
    # Quick test with silly example sentences
    chunks = [
        "Jupiter is the largest planet in the solar system.",
        "The heart pumps blood through the body.",
        "Saturn has beautiful rings made of ice and rock.",
    ]
    fm = FingerprintMaker()
    fm.fit(chunks)

    question = "Which planet has rings?"
    results = fm.most_similar(question, chunks, top_k=2)

    print(f"Question: {question}\n")
    for chunk, score in results:
        print(f"Score {score:.3f} -> {chunk}")
