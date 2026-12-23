"""Vector storage. Uses Pinecone when PINECONE_API_KEY is set, and otherwise a small stand-in.

Pinecone retired its own local emulator in October 2026, so the stand-in below offers just
the calls this project needs, with the same inputs and results.
"""

import os
import time

import numpy as np

NAME = os.getenv("PINECONE_INDEX", "chronorag-days")


class LocalIndex:
    """Exact nearest-neighbour search in memory, with Pinecone's filter format."""

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.ids: list[str] = []
        self.meta: list[dict] = []
        self.values = np.zeros((0, dimension), np.float32)

    def upsert(self, records: list[dict]) -> None:
        new = {r["id"] for r in records}
        keep = [i for i, key in enumerate(self.ids) if key not in new]
        self.ids = [self.ids[i] for i in keep] + [r["id"] for r in records]
        self.meta = [self.meta[i] for i in keep] + [r["metadata"] for r in records]
        self.values = np.vstack([self.values[keep], np.array([r["values"] for r in records], np.float32)])

    def query(self, vector, top_k: int, before: int, kinds: list[int]) -> list[tuple[str, float]]:
        fits = [i for i, m in enumerate(self.meta) if m["day_number"] < before and m["kind"] in kinds]
        distance = ((self.values[fits] - np.asarray(vector, np.float32)) ** 2).sum(1)
        return [(self.ids[fits[i]], float(distance[i])) for i in np.argsort(distance, kind="stable")[:top_k]]


class PineconeIndex:
    def __init__(self, dimension: int):
        from pinecone import Pinecone, ServerlessSpec

        self.client = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        if not self.client.has_index(NAME):
            self.client.create_index(name=NAME, dimension=dimension, metric="euclidean",
                                     spec=ServerlessSpec(cloud="aws", region="us-east-1"))
        self.index = self.client.Index(name=NAME)

    def upsert(self, records: list[dict]) -> None:
        for i in range(0, len(records), 200):
            self.index.upsert(vectors=records[i : i + 200])
        # Pinecone is eventually consistent: new vectors take a moment to appear in searches
        for _ in range(60):
            if self.index.describe_index_stats().total_vector_count >= len(records):
                return
            time.sleep(2)
        raise TimeoutError("Pinecone has not finished indexing")

    def query(self, vector, top_k: int, before: int, kinds: list[int]) -> list[tuple[str, float]]:
        reply = self.index.query(
            vector=[float(x) for x in vector], top_k=top_k,
            filter={"day_number": {"$lt": before}, "kind": {"$in": kinds}})
        return [(m.id, float(m.score)) for m in reply.matches]


def is_real() -> bool:
    return bool(os.getenv("PINECONE_API_KEY"))


def open_index(dimension: int):
    return PineconeIndex(dimension) if is_real() else LocalIndex(dimension)
