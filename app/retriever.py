"""Part D & E retrieval engine: ChromaDB cosine index, BM25, Hybrid RRF, and Cross-Encoder."""
import json
import os
import re
from typing import Dict, List, Optional
import chromadb
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "help_center"
HELP_CENTER_PATH = "data/help_center.json"


def tokenize_alnum(text: str) -> List[str]:
    """Regex tokeniser splitting on anything other than letters and digits."""
    return re.findall(r"[a-z0-9]+", text.lower())


def load_help_center(path: str = HELP_CENTER_PATH) -> List[Dict]:
    """Load policy docs and format each as '<doc_id>: <text>' with 2-letter category."""
    with open(path, "r", encoding="utf-8") as f:
        raw_docs = json.load(f)

    docs = []
    for item in raw_docs:
        doc_id = item["doc_id"]
        text = item["text"]
        category = doc_id.split("-")[1]  # Two letters after ZPOL-
        docs.append(
            {
                "doc_id": doc_id,
                "text": text,
                "indexed_text": f"{doc_id}: {text}",
                "category": category,
            }
        )
    return docs


def build_chroma_index(
    chroma_dir: str = CHROMA_DIR,
    help_center_path: str = HELP_CENTER_PATH,
    embed_model_name: str = EMBED_MODEL_NAME,
) -> Dict:
    """Embed help_center.json with normalised vectors and persist in a cosine Chroma collection."""
    docs = load_help_center(help_center_path)
    raw_texts = [d["text"] for d in docs]
    indexed_texts = [d["indexed_text"] for d in docs]

    # Measure longest document lengths & confirm RecursiveCharacterTextSplitter(300) keeps 18 single chunks
    max_raw_len = max(len(t) for t in raw_texts)
    max_indexed_len = max(len(t) for t in indexed_texts)
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
    raw_chunks = sum(len(splitter.split_text(t)) for t in raw_texts)
    indexed_chunks = sum(len(splitter.split_text(t)) for t in indexed_texts)
    assert raw_chunks == len(docs), f"Expected {len(docs)} raw chunks, got {raw_chunks}"
    assert indexed_chunks == len(docs), f"Expected {len(docs)} indexed chunks, got {indexed_chunks}"

    # Embed with normalised unit-length vectors and assert dimension + unit norm
    embedder = SentenceTransformer(embed_model_name)
    embeddings = embedder.encode(indexed_texts, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    expected_dim = embedder.get_sentence_embedding_dimension()
    assert embeddings.shape == (len(docs), expected_dim), f"Unexpected embedding shape: {embeddings.shape}"
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6), f"Vectors are not unit length! Norms: {norms}"

    # Rebuild persisted ChromaDB collection with cosine distance space
    os.makedirs(chroma_dir, exist_ok=True)
    client = chromadb.PersistentClient(path=chroma_dir)
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(name=COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.add(
        ids=[d["doc_id"] for d in docs],
        documents=indexed_texts,
        embeddings=embeddings.tolist(),
        metadatas=[{"category": d["category"]} for d in docs],
    )

    return {
        "collection_count": int(collection.count()),
        "embedding_dim": int(expected_dim),
        "max_norm_err": float(np.max(np.abs(norms - 1.0))),
        "max_raw_len": int(max_raw_len),
        "max_indexed_len": int(max_indexed_len),
        "raw_chunks": int(raw_chunks),
        "indexed_chunks": int(indexed_chunks),
    }


class HelpCenterRetriever:
    """Provides Dense, BM25, Hybrid RRF, and Cross-Encoder retrieval over help_center.json."""

    def __init__(
        self,
        chroma_dir: str = CHROMA_DIR,
        help_center_path: str = HELP_CENTER_PATH,
        embed_model_name: str = EMBED_MODEL_NAME,
        rerank_model_name: str = RERANK_MODEL_NAME,
    ):
        self.chroma_dir = chroma_dir
        self.docs = load_help_center(help_center_path)
        self.doc_lookup = {d["doc_id"]: d for d in self.docs}
        self.embedder = SentenceTransformer(embed_model_name)
        self.rerank_model_name = rerank_model_name
        self._cross_encoder: Optional[CrossEncoder] = None

        # Ensure persisted Chroma collection exists
        client = chromadb.PersistentClient(path=chroma_dir)
        existing = [c.name for c in client.list_collections()]
        if COLLECTION_NAME not in existing:
            build_chroma_index(chroma_dir, help_center_path, embed_model_name)
            client = chromadb.PersistentClient(path=chroma_dir)
        self.collection = client.get_collection(name=COLLECTION_NAME)

        # Build BM25 over regex-tokenised "<doc_id>: <text>" strings
        self.bm25_corpus = [tokenize_alnum(d["indexed_text"]) for d in self.docs]
        self.bm25 = BM25Okapi(self.bm25_corpus)

    @property
    def cross_encoder(self) -> CrossEncoder:
        if self._cross_encoder is None:
            self._cross_encoder = CrossEncoder(self.rerank_model_name)
        return self._cross_encoder

    def retrieve_dense(
        self, query: str, top_k: int = 10, where: Optional[Dict] = None
    ) -> List[Dict]:
        """Dense cosine similarity search via ChromaDB (similarity = 1 - cosine distance)."""
        q_vec = self.embedder.encode([query], normalize_embeddings=True)[0]
        assert abs(float(np.linalg.norm(q_vec)) - 1.0) < 1e-6, "Query embedding not unit length!"

        if where is not None:
            matching_n = sum(
                1 for d in self.docs if all(d.get(k) == v for k, v in where.items())
            )
            n_results = min(top_k, max(1, matching_n))
        else:
            n_results = min(top_k, self.collection.count())

        res = self.collection.query(
            query_embeddings=[q_vec.tolist()],
            n_results=n_results,
            where=where,
            include=["documents", "distances", "metadatas"],
        )

        hits = []
        for doc_id, text, dist, meta in zip(
            res["ids"][0], res["documents"][0], res["distances"][0], res["metadatas"][0]
        ):
            hits.append(
                {
                    "doc_id": doc_id,
                    "text": text,
                    "category": meta["category"],
                    "distance": float(dist),
                    "score": float(1.0 - dist),
                }
            )
        return hits

    def top_dense_similarity(self, query: str) -> float:
        """Top-1 dense cosine similarity (1 - distance) for Task 4's threshold guardrail."""
        hits = self.retrieve_dense(query, top_k=1)
        return hits[0]["score"] if hits else 0.0

    def retrieve_bm25(self, query: str, top_k: int = 10) -> List[Dict]:
        """BM25 keyword retrieval returning strictly positive-score documents."""
        q_tokens = tokenize_alnum(query)
        scores = self.bm25.get_scores(q_tokens)
        ranked = [
            (idx, float(sc)) for idx, sc in enumerate(scores) if sc > 0.0
        ]
        ranked.sort(key=lambda x: (-x[1], self.docs[x[0]]["doc_id"]))
        hits = []
        for idx, sc in ranked[:top_k]:
            d = self.docs[idx]
            hits.append(
                {
                    "doc_id": d["doc_id"],
                    "text": d["indexed_text"],
                    "category": d["category"],
                    "score": sc,
                }
            )
        return hits

    def retrieve_hybrid(
        self, query: str, top_k: int = 10, rrf_k: int = 60
    ) -> List[Dict]:
        """Reciprocal Rank Fusion over top-10 dense and top-10 BM25 results (k=60)."""
        dense_hits = self.retrieve_dense(query, top_k=10)
        bm25_hits = self.retrieve_bm25(query, top_k=10)

        rrf_scores: Dict[str, float] = {}
        for rank, h in enumerate(dense_hits, start=1):
            rrf_scores[h["doc_id"]] = rrf_scores.get(h["doc_id"], 0.0) + 1.0 / (rrf_k + rank)
        for rank, h in enumerate(bm25_hits, start=1):
            rrf_scores[h["doc_id"]] = rrf_scores.get(h["doc_id"], 0.0) + 1.0 / (rrf_k + rank)

        ordered = sorted(rrf_scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]
        return [
            {
                "doc_id": doc_id,
                "text": self.doc_lookup[doc_id]["indexed_text"],
                "category": self.doc_lookup[doc_id]["category"],
                "score": float(sc),
            }
            for doc_id, sc in ordered
        ]

    def retrieve_rerank(
        self, query: str, top_k: int = 10, rrf_k: int = 60
    ) -> List[Dict]:
        """Re-order Hybrid RRF top-10 candidates with the local Cross-Encoder."""
        candidates = self.retrieve_hybrid(query, top_k=10, rrf_k=rrf_k)
        if not candidates:
            return []
        pairs = [(query, c["text"]) for c in candidates]
        ce_scores = self.cross_encoder.predict(pairs)
        rescored = []
        for c, sc in zip(candidates, ce_scores):
            item = dict(c)
            item["score"] = float(sc)
            rescored.append(item)
        rescored.sort(key=lambda x: (-x["score"], x["doc_id"]))
        return rescored[:top_k]