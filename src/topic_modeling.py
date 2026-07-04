"""Topic modeling utilities with a dependency-free fallback backend."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from src.preprocess import DocumentRecord

TOPIC_STOP_TERMS = {
    "ap",
    "aspx",
    "com",
    "first",
    "friday",
    "fullquote",
    "href",
    "http",
    "inc",
    "monday",
    "n",
    "new",
    "one",
    "quickinfo",
    "reuters",
    "said",
    "shares",
    "software",
    "stocks",
    "target",
    "thursday",
    "ticker",
    "time",
    "tuesday",
    "two",
    "u",
    "us",
    "w",
    "wednesday",
    "week",
    "weeks",
    "year",
    "years",
    "www",
    "yesterday",
}


@dataclass(frozen=True)
class TopicSummary:
    """Small summary object for one discovered topic."""

    topic_id: int
    seed_term: str
    document_count: int
    top_terms: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class TopicModelResult:
    """Container for backend metadata and discovered topics."""

    backend: str
    topics: list[TopicSummary]


def _document_frequency(records: Iterable[DocumentRecord]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for record in records:
        counts.update(set(record.tokens))
    return counts


def build_frequency_topics(
    records: list[DocumentRecord],
    *,
    num_topics: int = 8,
    top_terms_per_topic: int = 8,
    min_document_frequency: int = 20,
    max_document_frequency_ratio: float = 0.20,
) -> list[TopicSummary]:
    """Build simple topic summaries from term co-occurrence patterns.

    This fallback is not a full probabilistic topic model. It chooses strong
    seed terms with moderate document frequency, gathers documents containing
    those seeds, and summarizes the most distinctive co-occurring terms.
    """

    if not records:
        return []

    doc_frequency = _document_frequency(records)
    total_docs = len(records)
    max_document_frequency = max(1, int(total_docs * max_document_frequency_ratio))

    candidate_terms = [
        term
        for term, count in doc_frequency.most_common()
        if min_document_frequency <= count <= max_document_frequency
        and term not in TOPIC_STOP_TERMS
    ]

    topics: list[TopicSummary] = []
    used_seed_terms: set[str] = set()

    for term in candidate_terms:
        if len(topics) >= num_topics:
            break
        if term in used_seed_terms:
            continue

        topic_documents = [record for record in records if term in record.tokens]
        if len(topic_documents) < min_document_frequency:
            continue

        cooccurrence = Counter()
        for record in topic_documents:
            cooccurrence.update(set(record.tokens))

        ranked_terms: list[tuple[str, float]] = []
        for candidate, count in cooccurrence.items():
            if candidate == term or candidate in TOPIC_STOP_TERMS:
                continue
            global_df = doc_frequency[candidate]
            specificity = math.log(1 + (total_docs / max(1, global_df)))
            score = count * specificity
            ranked_terms.append((candidate, score))

        ranked_terms.sort(key=lambda item: item[1], reverse=True)
        top_terms = tuple(ranked_terms[:top_terms_per_topic])
        if not top_terms:
            continue

        used_seed_terms.add(term)
        topics.append(
            TopicSummary(
                topic_id=len(topics),
                seed_term=term,
                document_count=len(topic_documents),
                top_terms=top_terms,
            )
        )

    return topics


def build_lda_topics(
    records: list[DocumentRecord],
    *,
    num_topics: int = 8,
    top_terms_per_topic: int = 8,
    passes: int = 3,
    random_state: int = 42,
    max_documents: int = 20000,
) -> list[TopicSummary]:
    """Train a real LDA model with gensim when the dependency is available."""

    try:
        from gensim import corpora
        from gensim.models.ldamodel import LdaModel
    except ModuleNotFoundError as exc:
        raise RuntimeError("gensim is not available for LDA topic modeling") from exc

    working_records = records[:max_documents] if max_documents else records
    token_lists = [
        [token for token in record.tokens if token not in TOPIC_STOP_TERMS]
        for record in working_records
        if record.tokens
    ]
    token_lists = [tokens for tokens in token_lists if tokens]
    if not token_lists:
        return []

    dictionary = corpora.Dictionary(token_lists)
    dictionary.filter_extremes(no_below=20, no_above=0.2, keep_n=20000)
    corpus = [dictionary.doc2bow(tokens) for tokens in token_lists]
    corpus = [bag for bag in corpus if bag]
    if not corpus:
        return []

    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        chunksize=2000,
        passes=passes,
        random_state=random_state,
    )

    topics: list[TopicSummary] = []
    for topic_id in range(num_topics):
        terms = lda_model.show_topic(topic_id, topn=top_terms_per_topic)
        if not terms:
            continue

        seed_term = terms[0][0]
        document_count = sum(
            1
            for bag in corpus
            if any(topic == topic_id for topic, _ in lda_model.get_document_topics(bag))
        )
        topics.append(
            TopicSummary(
                topic_id=topic_id,
                seed_term=seed_term,
                document_count=document_count,
                top_terms=tuple((term, float(weight)) for term, weight in terms),
            )
        )

    return topics


def build_topics(
    records: list[DocumentRecord],
    *,
    num_topics: int = 8,
    top_terms_per_topic: int = 8,
    preferred_backend: str = "auto",
) -> TopicModelResult:
    """Build topics with real LDA when possible, else fall back gracefully."""

    if preferred_backend not in {"auto", "lda", "frequency_fallback"}:
        raise ValueError(f"Unsupported topic backend: {preferred_backend}")

    if preferred_backend in {"auto", "lda"}:
        try:
            lda_topics = build_lda_topics(
                records,
                num_topics=num_topics,
                top_terms_per_topic=top_terms_per_topic,
            )
            return TopicModelResult(backend="gensim_lda", topics=lda_topics)
        except RuntimeError:
            if preferred_backend == "lda":
                raise

    fallback_topics = build_frequency_topics(
        records,
        num_topics=num_topics,
        top_terms_per_topic=top_terms_per_topic,
    )
    return TopicModelResult(backend="frequency_fallback", topics=fallback_topics)


def format_topics(topics: list[TopicSummary]) -> str:
    """Format topic summaries into a readable text artifact."""

    lines: list[str] = []
    for topic in topics:
        top_terms = ", ".join(f"{term} ({score:.2f})" for term, score in topic.top_terms)
        lines.extend(
            [
                f"Topic {topic.topic_id + 1}",
                f"Seed term: {topic.seed_term}",
                f"Document count: {topic.document_count}",
                f"Top terms: {top_terms}",
                "",
            ]
        )
    return "\n".join(lines).rstrip()
