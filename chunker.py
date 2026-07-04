"""
chunker.py
----------
Think of this like cutting a big book into little index cards.
Why? Because computers get confused if you show them a WHOLE book at once
when trying to find one specific answer. Small cards are easier to search through.

We cut the text by number of WORDS, and we let neighboring cards
share a few words at the edges (called "overlap"), so we don't
accidentally cut a sentence in half and lose its meaning.
"""

def chunk_text(text: str, chunk_size: int = 120, overlap: int = 20):
    """
    Splits `text` into a list of chunks (index cards).

    chunk_size = how many words go on each card
    overlap    = how many words repeat between one card and the next
                 (like keeping your finger on the last line while turning the page)
    """
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)

        # Move the start forward, but step back a little bit (overlap)
        # so we don't lose context between cards.
        start = end - overlap

    return chunks


if __name__ == "__main__":
    # Quick test: cut a tiny paragraph to see how it works
    sample = "This is a test. " * 50
    result = chunk_text(sample, chunk_size=20, overlap=5)
    print(f"Made {len(result)} chunks from the sample text.")
    print("First chunk looks like:")
    print(result[0])
