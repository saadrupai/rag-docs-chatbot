"""GraphRAG on Neo4j: vector search plus entity links between chunks.

Graph model:
    (:Document {id})-[:HAS_CHUNK]->(:Chunk {doc_id, idx, text, embedding})
    (:Chunk)-[:NEXT]->(:Chunk)                     reading order within a document
    (:Chunk)-[:MENTIONS]->(:Entity {key, name})    plans, regions, products, acronyms...

Retrieval:
 1. Seed candidates with Neo4j's vector index (cosine similarity).
 2. Find entities named in the question (e.g. "Pro", "API") and pull in every chunk that
    MENTIONS them, even if its wording is far from the question.
 3. Score = cosine + entity_weight * (share of question entities the chunk mentions).

A second hop (entities co-mentioned with the question's entities, e.g. SSO -> Enterprise
-> Enterprise support times) was tried and measured no gain on eval/: in flat documents
one chunk often mentions every plan, so co-occurrence links nearly everything. It pays
off on relationship-rich data (service dependency maps, org charts), not FAQ-style docs.

Step 2 is what plain vector search can't do: for "What does the Pro plan cost and what
is its API rate limit?" the price and the rate limit live in different sections, but both
mention the entity "Pro", so the graph brings both into the top k.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

from .chunking import Chunk
from .embeddings import Embedder
from .index import Hit

_WORD = r"[A-Z][A-Za-z0-9&+-]*"
_CAP_PHRASE = re.compile(rf"\b{_WORD}(?:\s+{_WORD})*")
_ACRONYM = re.compile(r"\b[A-Z]{2,}[A-Z0-9-]*\b")
_SENT_START = re.compile(r"(?:^|[.!?:]\s+|#+\s*|\n\s*[#*-]*\s*)$")
# Capitalised words that are ordinary English, usually from headings or sentence openers
# ("## Refund policy New customers..."). They break phrases and are never entities.
_COMMON = frozenset("""
a about after all an and annual any are as at backups be billing by can changing closure customer
customers data databases during each export faq for from gb handbook if ii in invoices is it keys
limits live methods migrations new of on operations or our outages payment plan plans policy pricing
refund refunds regions security settings support the this to type we when with you your
""".split())


def extract_entities(text: str, known: set[str] | None = None) -> set[str]:
    """Cheap, offline entity extraction: acronyms (SSO, TLS, AES-256, API) and capitalised
    phrases (Enterprise, EU West, American Express). A capitalised word at the start of a
    sentence only counts if it is already a ``known`` entity, which filters out ordinary
    sentence openers ("Refunds", "Each"). Returns lowercase keys."""
    known = known or set()
    found: set[str] = {m.group(0).lower() for m in _ACRONYM.finditer(text)}
    for m in _CAP_PHRASE.finditer(text):
        phrase = m.group(0)
        at_start = bool(_SENT_START.search(text[: m.start()]))
        words = phrase.split()
        if at_start:
            words = words[1:] if words[0].lower() not in known else words
        # Split the run at common words: "Security All data" -> nothing, "Acme Cloud Billing" -> "acme cloud".
        part: list[str] = []
        for w in words + [""]:
            if w and w.lower() not in _COMMON:
                part.append(w)
                continue
            if part:
                found.add(" ".join(part).lower())
                if len(part) > 1:  # also index each word: "US East" -> "east" is noise, but "Asia Pacific" -> "asia"
                    found.update(x.lower() for x in part if len(x) > 3)
            part = []
    return {k for k in found if len(k) > 1 and k not in _COMMON}


def build_entity_vocab(chunks: list[Chunk]) -> set[str]:
    """Two passes: first collect entities seen mid-sentence, then use them to accept the
    same words at sentence starts."""
    mid = set()
    for c in chunks:
        mid |= extract_entities(c.text)
    return mid


def entities_in_question(question: str, vocab: set[str]) -> set[str]:
    """Match known entity keys as whole words/phrases, case-insensitively, so lowercase
    questions ("how much is the pro plan") still link to the "pro" entity."""
    q = " " + re.sub(r"[^a-z0-9&+-]+", " ", question.lower()) + " "
    return {e for e in vocab if f" {e} " in q}


class Neo4jGraphIndex:
    def __init__(self, url: str, user: str, password: str, embedder: Embedder,
                 min_cosine: float = 0.0, candidates: int = 20, entity_weight: float = 0.15,
                 label_prefix: str = "", max_entity_share: float = 0.4) -> None:
        from neo4j import GraphDatabase

        self.embedder, self.min_cosine = embedder, min_cosine
        self.candidates, self.entity_weight = candidates, entity_weight
        self.max_entity_share = max_entity_share
        p = label_prefix
        if p and not p.isalnum():
            raise ValueError("label_prefix must be alphanumeric")
        # Separate labels let the eval run beside the app's data in one database.
        self.L = {"doc": f"{p}Document", "chunk": f"{p}Chunk", "ent": f"{p}Entity"}
        self._index = f"{p.lower()}chunk_embedding_{embedder.dim}"
        # Notifications off: on an empty graph Neo4j warns that MENTIONS doesn't exist yet.
        self._driver = GraphDatabase.driver(url, auth=(user, password), notifications_min_severity="OFF")
        self._driver.verify_connectivity()
        self._lock = threading.Lock()
        self._vocab: set[str] = set()
        self._linkable: set[str] = set()
        L = self.L
        self._run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (c:{L['chunk']}) REQUIRE (c.doc_id, c.idx) IS UNIQUE")
        self._run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (e:{L['ent']}) REQUIRE e.key IS UNIQUE")
        self._run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (d:{L['doc']}) REQUIRE d.id IS UNIQUE")
        self._run(f"""CREATE VECTOR INDEX {self._index} IF NOT EXISTS FOR (c:{L['chunk']}) ON (c.embedding)
                      OPTIONS {{indexConfig: {{`vector.dimensions`: {embedder.dim},
                                               `vector.similarity_function`: 'cosine'}}}}""")
        self._run("CALL db.awaitIndexes(60)")
        self._refresh_vocab()

    def _run(self, query: str, **params):
        return self._driver.execute_query(query, params).records

    def _refresh_vocab(self) -> None:
        """Entities mentioned by more than ``max_entity_share`` of all chunks (e.g. the company
        name) carry no signal, like stop words in search, so questions never link through them."""
        L = self.L
        total = self._run(f"MATCH (c:{L['chunk']}) RETURN count(c) AS n")[0]["n"] or 1
        rows = self._run(f"MATCH (e:{L['ent']})<-[m:MENTIONS]-() RETURN e.key AS k, count(m) AS n")
        self._vocab = {r["k"] for r in rows}
        self._linkable = {r["k"] for r in rows if r["n"] / total <= self.max_entity_share}

    # --- writes ---------------------------------------------------------------
    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        L = self.L
        vocab = self._vocab | build_entity_vocab(chunks)
        vecs = self.embedder.embed([c.text for c in chunks])
        rows = [{"doc": c.doc_id, "idx": c.index, "text": c.text, "emb": v,
                 "ents": sorted(extract_entities(c.text, vocab))} for c, v in zip(chunks, vecs)]
        with self._lock:
            self._run(f"""
                UNWIND $rows AS r
                MERGE (d:{L['doc']} {{id: r.doc}})
                MERGE (c:{L['chunk']} {{doc_id: r.doc, idx: r.idx}})
                SET c.text = r.text
                WITH d, c, r
                CALL db.create.setNodeVectorProperty(c, 'embedding', r.emb)
                MERGE (d)-[:HAS_CHUNK]->(c)
                WITH c, r
                OPTIONAL MATCH (c)-[old:MENTIONS]->(:{L['ent']}) DELETE old
                WITH DISTINCT c, r
                UNWIND r.ents AS key
                MERGE (e:{L['ent']} {{key: key}}) ON CREATE SET e.name = key
                MERGE (c)-[:MENTIONS]->(e)""", rows=rows)
            docs = sorted({c.doc_id for c in chunks})
            self._run(f"""
                UNWIND $docs AS doc
                MATCH (c:{L['chunk']} {{doc_id: doc}})
                WITH doc, c ORDER BY c.idx
                WITH doc, collect(c) AS cs
                UNWIND range(0, size(cs) - 2) AS i
                WITH cs[i] AS a, cs[i + 1] AS b
                MERGE (a)-[:NEXT]->(b)""", docs=docs)
            self._refresh_vocab()

    def remove_doc(self, doc_id: str) -> int:
        L = self.L
        with self._lock:
            n = self._run(f"MATCH (c:{L['chunk']} {{doc_id: $d}}) RETURN count(c) AS n", d=doc_id)[0]["n"]
            self._run(f"MATCH (c:{L['chunk']} {{doc_id: $d}}) DETACH DELETE c", d=doc_id)
            self._run(f"MATCH (d:{L['doc']} {{id: $d}}) DETACH DELETE d", d=doc_id)
            self._run(f"MATCH (e:{L['ent']}) WHERE NOT (e)<-[:MENTIONS]-() DELETE e")
            self._refresh_vocab()
            return n

    def drop(self) -> None:
        with self._lock:
            for label in self.L.values():
                self._run(f"MATCH (n:{label}) DETACH DELETE n")
            self._vocab = set()

    # --- reads ----------------------------------------------------------------
    def __len__(self) -> int:
        return self._run(f"MATCH (c:{self.L['chunk']}) RETURN count(c) AS n")[0]["n"]

    def doc_ids(self) -> list[str]:
        return [r["id"] for r in self._run(f"MATCH (d:{self.L['doc']}) RETURN d.id AS id ORDER BY id")]

    def search(self, query: str, k: int = 4) -> list[Hit]:
        L = self.L
        q = self.embedder.embed_query(query)
        qents = sorted(entities_in_question(query, self._linkable))
        rows = self._run(f"""
            CALL db.index.vector.queryNodes($index, $n, $q) YIELD node
            WITH collect(node) AS seeds
            // entity hop: chunks that mention an entity named in the question
            OPTIONAL MATCH (e:{L['ent']})<-[:MENTIONS]-(linked:{L['chunk']}) WHERE e.key IN $qents
            WITH seeds, collect(DISTINCT linked) AS linked
            WITH seeds + linked AS cands
            UNWIND cands AS c
            WITH DISTINCT c
            OPTIONAL MATCH (c)-[:MENTIONS]->(e:{L['ent']}) WHERE e.key IN $qents
            RETURN c.doc_id AS doc, c.idx AS idx, c.text AS text, collect(e.key) AS matched,
                   // Neo4j returns cosine rescaled to [0, 1] as (1 + cos) / 2; convert back to raw cosine
                   // so the guardrail threshold means the same as with pgvector.
                   2 * vector.similarity.cosine(c.embedding, $q) - 1 AS cos""",
            index=self._index, n=self.candidates, q=q, qents=qents)
        hits = []
        for r in rows:
            share = len(r["matched"]) / len(qents) if qents else 0.0
            score = r["cos"] + self.entity_weight * share
            hits.append(Hit(Chunk(r["doc"], r["idx"], r["text"]), score,
                            {"cosine": r["cos"], "entities": r["matched"]}))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]

    def is_confident(self, hits: list[Hit]) -> bool:
        """Same semantic guardrail as vector search: entity links widen recall but are not, on
        their own, evidence that the docs answer the question."""
        return any(h.meta.get("cosine", -1.0) >= self.min_cosine for h in hits)

    def save(self, path: Path) -> None:  # Neo4j is durable
        pass

    def entity_stats(self, top: int = 15) -> list[tuple[str, int]]:
        rows = self._run(f"""MATCH (e:{self.L['ent']})<-[m:MENTIONS]-() RETURN e.key AS k, count(m) AS n
                             ORDER BY n DESC, k LIMIT $top""", top=top)
        return [(r["k"], r["n"]) for r in rows]

    def close(self) -> None:
        self._driver.close()

