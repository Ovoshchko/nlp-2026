from collections import Counter, defaultdict
from math import log1p

from sklearn.feature_extraction.text import CountVectorizer


tokenize = CountVectorizer().build_analyzer()


def build_search_index(corpus):
    documents = {}
    postings = defaultdict(list)
    term_counts = {}
    document_lengths = {}
    for document in corpus.itertuples(index=False):
        key = (document.split, document.id)
        counts = Counter(tokenize(document.text))
        documents[key] = document.text
        term_counts[key] = counts
        document_lengths[key] = sum(counts.values())
        for token in counts:
            postings[token].append(key)
    return documents, dict(postings), term_counts, document_lengths


def search_bm25(query, postings, term_counts, document_lengths, top_k=5, k1=1.5, b=0.75):
    """Return (document key, score) pairs in descending BM25 order."""
    if top_k <= 0 or not document_lengths:
        return []

    doc_count = len(document_lengths)
    avg_length = sum(document_lengths.values()) / doc_count
    if not avg_length:
        return []

    scores = defaultdict(float)
    for token in dict.fromkeys(tokenize(query)):
        matches = postings.get(token, [])
        if not matches:
            continue
        doc_freq = len(matches)
        idf = log1p((doc_count - doc_freq + 0.5) / (doc_freq + 0.5))
        for key in matches:
            frequency = term_counts[key][token]
            length_factor = 1 - b + b * document_lengths[key] / avg_length
            scores[key] += idf * frequency * (k1 + 1) / (frequency + k1 * length_factor)

    return sorted(scores.items(), key=lambda hit: (-hit[1], hit[0]))[:top_k]
