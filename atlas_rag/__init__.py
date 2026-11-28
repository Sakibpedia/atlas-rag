"""Atlas RAG — an agentic retrieval engine built with NumPy only.

Pipeline: BPE tokenizer -> BM25 + LSA dense retrieval -> reciprocal rank fusion
-> learned logistic reranker -> plan/reflect agent loop -> grounded extractive
answers with citations -> reproducible IR evaluation.
"""

from .agent import Answer, QueryAgent
from .index import Document, RAGIndex, ScoredDocument
from .tokenizer import BPETokenizer, train_bpe

__all__ = [
    "Answer",
    "QueryAgent",
    "Document",
    "RAGIndex",
    "ScoredDocument",
    "BPETokenizer",
    "train_bpe",
]
__version__ = "0.1.0"
