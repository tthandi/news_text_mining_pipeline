# News Text Mining Pipeline

An end-to-end text mining project for a news corpus, covering preprocessing, retrieval, corpus aggregation, topic modeling, and embedding-based sequence experiments.

This repository is a cleaned and unified rebuild of earlier course-work ideas into a single public-facing NLP and information retrieval project.

## Highlights

- shared preprocessing pipeline for a Reuters-style news dataset
- binary-overlap and BM25-style retrieval baselines
- local MapReduce-style word-frequency aggregation
- topic modeling with a real `gensim` LDA backend
- Word2Vec-based sequence modeling with stopword and activation comparisons

## Repository Structure

```text
news-text-mining-pipeline/
  data/
    raw/
      train.csv
      test.csv
    stopwords.txt
  outputs/
    retrieval_examples.md
    mapreduce_examples.md
    topic_examples.md
    topics.txt
    sequence_examples.md
    sequence_results.json
    sequence_results.txt
  scripts/
    smoke_test_preprocess.py
    demo_retrieval.py
    run_mapreduce_local.py
    run_topic_modeling.py
    run_sequence_modeling.py
  src/
    preprocess.py
    retrieval/
    mapreduce/
    topic_modeling.py
    sequence_modeling.py
  requirements.txt
```

## Dataset

The project currently uses two CSV files:

- `data/raw/train.csv`
- `data/raw/test.csv`

They are headerless 3-column files interpreted as:

- column `0`: label
- column `1`: title
- column `2`: article text

## Setup

Create a Python environment and install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Quick Start

Run the preprocessing smoke test:

```bash
python scripts/smoke_test_preprocess.py
```

Run retrieval demos:

```bash
python scripts/demo_retrieval.py
```

Run local MapReduce-style aggregation:

```bash
python scripts/run_mapreduce_local.py
python scripts/write_mapreduce_example.py
```

Run topic modeling:

```bash
python scripts/run_topic_modeling.py
```

Run sequence modeling:

```bash
python scripts/run_sequence_modeling.py
```

## Methods

### Preprocessing

- normalizes whitespace and escaped text artifacts
- tokenizes alphabetic terms
- removes configurable stopwords
- filters common HTML/news-wire noise tokens

### Retrieval

- binary overlap baseline for fast lexical matching
- BM25-style retriever adapted from the original homework retrieval logic

### MapReduce Aggregation

- maps each document to `(term, doc_id, count)` rows
- reduces rows into postings lists and corpus-wide word-frequency artifacts
- runs locally without Hadoop or Colab dependencies

### Topic Modeling

- trains a `gensim` LDA model over the shared preprocessed corpus
- writes topic summaries and markdown-ready examples
- keeps a fallback backend in code for environments without `gensim`

### Sequence Modeling

- trains Word2Vec embeddings over the corpus
- builds 3-word context windows
- compares lightweight NumPy classifiers with `tanh` and `relu`
- compares stopwords retained vs removed

## Example Outputs

The repository includes curated outputs for quick inspection:

- `outputs/retrieval_examples.md`
- `outputs/mapreduce_examples.md`
- `outputs/topic_examples.md`
- `outputs/topics.txt`
- `outputs/sequence_examples.md`
- `outputs/sequence_results.json`
- `outputs/sequence_results.txt`

Large generated MapReduce intermediates are intentionally not checked in by default.

## Current Results Snapshot

- retrieval demos produce stable ranked outputs for several example queries
- local MapReduce aggregation completes over the full training corpus
- LDA topic modeling runs end to end with a real `gensim` backend
- the best current sequence-model setting is `include_stopwords=True` with `activation=relu`
- that sequence setup currently reaches about `13.8%` top-1 accuracy and `31.8%` top-5 accuracy on the held-out evaluation split

## Notes

- The sequence experiment is intentionally lightweight and designed for portability rather than deep-learning scale.
- Some generated artifacts are derived from a large corpus and may take time to rebuild from scratch.
