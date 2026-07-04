"""Embedding and sequence-model experiments rebuilt from HW3 ideas."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec

from src.preprocess import DEFAULT_TRAIN_PATH, DocumentRecord, load_corpus


CONTEXT_SIZE = 3
DEFAULT_VECTOR_SIZE = 50
DEFAULT_DOC_LIMIT = 12000
DEFAULT_SEQUENCE_LIMIT = 15000
DEFAULT_TARGET_VOCAB_SIZE = 250
MIN_SEQUENCE_TOKEN_LENGTH = 2


@dataclass(frozen=True)
class SequenceExperimentResult:
    """Summary metrics for one sequence-modeling experiment."""

    include_stopwords: bool
    activation: str
    train_sequences: int
    test_sequences: int
    loss: float
    top1_accuracy: float
    top5_accuracy: float
    longest_doc_context: tuple[str, ...]
    predicted_words: tuple[str, str]
    actual_words: tuple[str, str]


class EmbeddingSequenceClassifier:
    """Small NumPy MLP classifier over Word2Vec context embeddings."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        *,
        activation: str,
        seed: int = 42,
    ) -> None:
        if activation not in {"tanh", "relu"}:
            raise ValueError(f"Unsupported activation: {activation}")

        rng = np.random.default_rng(seed)
        self.activation_name = activation
        self.w1 = rng.normal(0.0, 0.05, size=(input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.w2 = rng.normal(0.0, 0.05, size=(hidden_dim, output_dim))
        self.b2 = np.zeros(output_dim)

    def _activate(self, values: np.ndarray) -> np.ndarray:
        if self.activation_name == "tanh":
            return np.tanh(values)
        return np.maximum(values, 0.0)

    def _activation_grad(self, pre_activation: np.ndarray) -> np.ndarray:
        if self.activation_name == "tanh":
            activated = np.tanh(pre_activation)
            return 1.0 - activated * activated
        return (pre_activation > 0).astype(np.float64)

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        return exponentials / exponentials.sum(axis=1, keepdims=True)

    def predict_proba(self, inputs: np.ndarray) -> np.ndarray:
        hidden_pre = inputs @ self.w1 + self.b1
        hidden = self._activate(hidden_pre)
        logits = hidden @ self.w2 + self.b2
        return self._softmax(logits)

    def fit(
        self,
        inputs: np.ndarray,
        targets: np.ndarray,
        *,
        epochs: int = 16,
        batch_size: int = 128,
        learning_rate: float = 0.03,
    ) -> None:
        sample_count = len(inputs)
        if sample_count == 0:
            return

        class_count = self.b2.shape[0]
        target_one_hot = np.eye(class_count)[targets]

        for _ in range(epochs):
            for start in range(0, sample_count, batch_size):
                end = min(start + batch_size, sample_count)
                batch_x = inputs[start:end]
                batch_y = target_one_hot[start:end]

                hidden_pre = batch_x @ self.w1 + self.b1
                hidden = self._activate(hidden_pre)
                logits = hidden @ self.w2 + self.b2
                probabilities = self._softmax(logits)

                error = (probabilities - batch_y) / len(batch_x)
                grad_w2 = hidden.T @ error
                grad_b2 = error.sum(axis=0)

                hidden_error = (error @ self.w2.T) * self._activation_grad(hidden_pre)
                grad_w1 = batch_x.T @ hidden_error
                grad_b1 = hidden_error.sum(axis=0)

                self.w2 -= learning_rate * grad_w2
                self.b2 -= learning_rate * grad_b2
                self.w1 -= learning_rate * grad_w1
                self.b1 -= learning_rate * grad_b1


def _build_word2vec(records: list[DocumentRecord], *, vector_size: int) -> Word2Vec:
    sentences = [list(record.tokens) for record in records if len(record.tokens) >= CONTEXT_SIZE + 2]
    return Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=5,
        min_count=3,
        workers=1,
        epochs=5,
        sg=1,
        seed=42,
    )


def _clean_sequence_tokens(record: DocumentRecord, model: Word2Vec) -> list[str]:
    return [
        token
        for token in record.tokens
        if token in model.wv and len(token) >= MIN_SEQUENCE_TOKEN_LENGTH and token.isalpha()
    ]


def _build_target_vocabulary(
    records: list[DocumentRecord],
    model: Word2Vec,
    *,
    size: int,
) -> tuple[dict[str, int], list[str]]:
    counts: Counter[str] = Counter()
    for record in records:
        counts.update(_clean_sequence_tokens(record, model))

    vocab_words = [word for word, _ in counts.most_common(size)]
    word_to_index = {word: index for index, word in enumerate(vocab_words)}
    return word_to_index, vocab_words


def _build_sequence_dataset(
    records: list[DocumentRecord],
    model: Word2Vec,
    *,
    sequence_limit: int,
    target_word_to_index: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    inputs: list[np.ndarray] = []
    targets: list[int] = []
    target_words: list[str] = []

    for record in records:
        tokens = _clean_sequence_tokens(record, model)
        for index in range(CONTEXT_SIZE, len(tokens)):
            target_token = tokens[index]
            if target_token not in target_word_to_index:
                continue

            context_tokens = tokens[index - CONTEXT_SIZE : index]
            context_vectors = [model.wv[token] for token in context_tokens]
            inputs.append(np.concatenate(context_vectors))
            targets.append(target_word_to_index[target_token])
            target_words.append(target_token)

            if len(inputs) >= sequence_limit:
                return np.vstack(inputs), np.array(targets, dtype=np.int64), target_words

    if not inputs:
        raise RuntimeError("No usable token sequences were generated for the sequence experiment.")

    return np.vstack(inputs), np.array(targets, dtype=np.int64), target_words


def _cross_entropy_loss(probabilities: np.ndarray, targets: np.ndarray) -> float:
    clipped = np.clip(probabilities[np.arange(len(targets)), targets], 1e-9, 1.0)
    return float(-np.mean(np.log(clipped)))


def _predict_next_word(
    classifier: EmbeddingSequenceClassifier,
    model: Word2Vec,
    target_index_to_word: list[str],
    context_tokens: tuple[str, ...],
) -> str:
    context_vector = np.concatenate([model.wv[token] for token in context_tokens]).reshape(1, -1)
    probabilities = classifier.predict_proba(context_vector)[0]
    return target_index_to_word[int(np.argmax(probabilities))]


def _predict_last_two_words(
    classifier: EmbeddingSequenceClassifier,
    model: Word2Vec,
    records: list[DocumentRecord],
    target_word_to_index: dict[str, int],
    target_index_to_word: list[str],
) -> tuple[tuple[str, ...], tuple[str, str], tuple[str, str]]:
    candidate_documents = []
    for record in records:
        tokens = _clean_sequence_tokens(record, model)
        if len(tokens) >= CONTEXT_SIZE + 2 and tokens[-1] in target_word_to_index and tokens[-2] in target_word_to_index:
            candidate_documents.append(tuple(tokens))

    if not candidate_documents:
        raise RuntimeError("No document is suitable for two-step next-word prediction.")

    longest_tokens = max(candidate_documents, key=len)
    context = longest_tokens[-(CONTEXT_SIZE + 2) : -2]
    actual_words = longest_tokens[-2:]

    first_prediction = _predict_next_word(classifier, model, target_index_to_word, context)
    second_context = (context[1], context[2], first_prediction)
    second_prediction = _predict_next_word(classifier, model, target_index_to_word, second_context)

    return context, (first_prediction, second_prediction), actual_words


def run_sequence_experiment(
    *,
    include_stopwords: bool,
    activation: str,
    corpus_path: str | Path = DEFAULT_TRAIN_PATH,
    doc_limit: int = DEFAULT_DOC_LIMIT,
    sequence_limit: int = DEFAULT_SEQUENCE_LIMIT,
    vector_size: int = DEFAULT_VECTOR_SIZE,
    target_vocab_size: int = DEFAULT_TARGET_VOCAB_SIZE,
) -> SequenceExperimentResult:
    """Run one embedding + next-word sequence experiment."""

    records = load_corpus(corpus_path, remove_stopwords=not include_stopwords)[:doc_limit]
    model = _build_word2vec(records, vector_size=vector_size)
    target_word_to_index, target_index_to_word = _build_target_vocabulary(
        records,
        model,
        size=target_vocab_size,
    )
    inputs, targets, _target_words = _build_sequence_dataset(
        records,
        model,
        sequence_limit=sequence_limit,
        target_word_to_index=target_word_to_index,
    )

    split_index = int(len(inputs) * 0.8)
    train_x, test_x = inputs[:split_index], inputs[split_index:]
    train_y, test_y = targets[:split_index], targets[split_index:]

    classifier = EmbeddingSequenceClassifier(
        input_dim=train_x.shape[1],
        hidden_dim=64,
        output_dim=len(target_index_to_word),
        activation=activation,
    )
    classifier.fit(train_x, train_y)

    probabilities = classifier.predict_proba(test_x)
    loss = _cross_entropy_loss(probabilities, test_y)

    predicted_indices = np.argsort(probabilities, axis=1)[:, ::-1]
    top1_hits = float(np.mean(predicted_indices[:, 0] == test_y))
    top5_hits = float(
        np.mean([target in row[:5] for row, target in zip(predicted_indices, test_y)])
    )

    context, predicted_words, actual_words = _predict_last_two_words(
        classifier,
        model,
        records,
        target_word_to_index,
        target_index_to_word,
    )

    return SequenceExperimentResult(
        include_stopwords=include_stopwords,
        activation=activation,
        train_sequences=len(train_x),
        test_sequences=len(test_x),
        loss=loss,
        top1_accuracy=top1_hits,
        top5_accuracy=top5_hits,
        longest_doc_context=context,
        predicted_words=predicted_words,
        actual_words=actual_words,
    )


def run_all_sequence_experiments() -> list[SequenceExperimentResult]:
    """Run the full stopword/activation comparison grid."""

    results: list[SequenceExperimentResult] = []
    for include_stopwords in (True, False):
        for activation in ("tanh", "relu"):
            results.append(
                run_sequence_experiment(
                    include_stopwords=include_stopwords,
                    activation=activation,
                )
            )
    return results


def format_sequence_results(results: list[SequenceExperimentResult]) -> str:
    """Format experiment results into a readable report."""

    lines: list[str] = []
    for result in results:
        lines.extend(
            [
                (
                    f"Experiment: include_stopwords={result.include_stopwords}, "
                    f"activation={result.activation}"
                ),
                f"Train sequences: {result.train_sequences}",
                f"Test sequences: {result.test_sequences}",
                f"Cross-entropy loss: {result.loss:.4f}",
                f"Top-1 accuracy: {result.top1_accuracy:.4f}",
                f"Top-5 accuracy: {result.top5_accuracy:.4f}",
                f"Longest-doc context: {', '.join(result.longest_doc_context)}",
                f"Predicted last two words: {', '.join(result.predicted_words)}",
                f"Actual last two words: {', '.join(result.actual_words)}",
                "",
            ]
        )
    return "\n".join(lines).rstrip()


def best_sequence_result(results: list[SequenceExperimentResult]) -> SequenceExperimentResult:
    """Select the best sequence experiment by top-1 accuracy, then top-5, then loss."""

    return max(results, key=lambda item: (item.top1_accuracy, item.top5_accuracy, -item.loss))


def sequence_results_to_json(results: list[SequenceExperimentResult]) -> str:
    """Serialize results into JSON for scripts and artifacts."""

    return json.dumps([asdict(result) for result in results], indent=2)
