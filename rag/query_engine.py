"""
Turns a voice query into a spoken-back answer using the rolling
scene knowledge base. Extractive, not generative: it returns the
most relevant recent scene description as-is, since Moondream2 is
vision-only and there's no separate text-generation model in the
stack to paraphrase retrieved context.
"""
from rag import store


def answer(query_text):
    matches = store.query(query_text, k=1)
    if not matches:
        return "I don't have any recent scene information yet."
    return matches[0]