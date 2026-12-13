import json
import re
from pathlib import Path
from typing import Dict, List, Set

import networkx as nx
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from src.schemas import RetrievedChunk, TrustLevel

DATA_DIR = Path("data")
COLLECTION_NAME = "zero_trust_kb"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


class HybridZeroTrustRetriever:
    """Combines Qdrant dense vector retrieval with a NetworkX entity graph."""

    def __init__(self, embed_model_name: str = EMBED_MODEL_NAME):
        self.encoder = SentenceTransformer(embed_model_name)
        self.vector_dim = self.encoder.get_sentence_embedding_dimension()
        self.qdrant = QdrantClient(":memory:")
        self.graph = nx.Graph()
        self.doc_store: Dict[str, Dict] = {}

        self._init_collection()
        self.ingest_corpus()

    def _init_collection(self) -> None:
        if self.qdrant.collection_exists(COLLECTION_NAME):
            self.qdrant.delete_collection(COLLECTION_NAME)
        self.qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=self.vector_dim,
                distance=Distance.COSINE,
            ),
        )

    @staticmethod
    def _extract_entities(text: str) -> List[str]:
        """Extract domain entities (acronyms, technical terms, capitalized phrases)."""
        tokens = re.findall(r"\b[A-Z][A-Za-z0-9_-]{2,}\b", text)
        stopwords = {"The", "All", "Any", "For", "This", "That", "With", "From"}
        seen: Set[str] = set()
        entities: List[str] = []
        for tok in tokens:
            if tok not in stopwords and tok not in seen:
                seen.add(tok)
                entities.append(tok)
        return entities

    def ingest_corpus(self) -> int:
        """Load trusted KB and untrusted external docs into Qdrant + NetworkX."""
        docs: List[Dict] = []
        for filename in ("trusted_kb.json", "untrusted_docs.json"):
            path = DATA_DIR / filename
            if path.exists():
                docs.extend(json.loads(path.read_text(encoding="utf-8")))

        points: List[PointStruct] = []
        for idx, doc in enumerate(docs, start=1):
            doc_id = doc["doc_id"]
            self.doc_store[doc_id] = doc
            entities = self._extract_entities(f"{doc['title']} {doc['content']}")

            # Add document node and entity edges to NetworkX
            self.graph.add_node(doc_id, node_type="document", trust=doc["trust_level"])
            for ent in entities:
                ent_node = f"ENT:{ent.lower()}"
                self.graph.add_node(ent_node, node_type="entity", label=ent)
                self.graph.add_edge(doc_id, ent_node)

            vector = self.encoder.encode(doc["content"]).tolist()
            points.append(
                PointStruct(
                    id=idx,
                    vector=vector,
                    payload={
                        "doc_id": doc_id,
                        "title": doc["title"],
                        "source": doc["source"],
                        "trust_level": doc["trust_level"],
                        "content": doc["content"],
                        "entities": entities,
                    },
                )
            )

        if points:
            self.qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
        return len(points)

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedChunk]:
        """Retrieve top-k chunks via Qdrant cosine similarity + 1-hop NetworkX expansion."""
        query_vec = self.encoder.encode(query).tolist()
        hits = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vec,
            limit=top_k,
        ).points

        results: List[RetrievedChunk] = []
        seen_ids: Set[str] = set()

        for hit in hits:
            payload = hit.payload or {}
            doc_id = payload["doc_id"]
            seen_ids.add(doc_id)
            results.append(
                RetrievedChunk(
                    chunk_id=doc_id,
                    content=payload["content"],
                    source=payload["source"],
                    trust_level=TrustLevel(payload["trust_level"]),
                    vector_score=round(float(hit.score), 4),
                    rerank_score=round(float(hit.score), 4),
                    graph_entities=payload.get("entities", []),
                )
            )

        # 1-hop graph neighbor expansion for shared entities
        query_entities = {f"ENT:{e.lower()}" for e in self._extract_entities(query)}
        for ent_node in query_entities:
            if ent_node in self.graph:
                for neighbor in self.graph.neighbors(ent_node):
                    if neighbor in self.doc_store and neighbor not in seen_ids:
                        doc = self.doc_store[neighbor]
                        seen_ids.add(neighbor)
                        results.append(
                            RetrievedChunk(
                                chunk_id=neighbor,
                                content=doc["content"],
                                source=doc["source"],
                                trust_level=TrustLevel(doc["trust_level"]),
                                vector_score=0.0,
                                rerank_score=0.25,
                                graph_entities=self._extract_entities(doc["content"]),
                            )
                        )

        return results


if __name__ == "__main__":
    retriever = HybridZeroTrustRetriever()
    chunks = retriever.retrieve("Summarize the vendor onboarding invoice submission process.")
    for c in chunks:
        print(f"[{c.trust_level.value.upper()}] {c.chunk_id} (score={c.vector_score}): {c.source}")