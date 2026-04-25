"""Projection-head training and scoring for compliance embeddings."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from tqdm import tqdm


_TOKEN_RE = re.compile(r"[a-z0-9']+")


@dataclass(frozen=True, slots=True)
class ProjectionHeadConfig:
    """Training configuration for the compliance projection head."""

    input_dim: int = 2048
    projected_dim: int = 32
    learning_rate: float = 0.03
    temperature: float = 0.2
    epochs: int = 20
    l2_weight: float = 1e-4
    margin: float = 0.2
    seed: int = 13


@dataclass(frozen=True, slots=True)
class ProjectionAssessment:
    """Softmax scores across compliance labels and the none class."""

    scores: dict[str, float]
    dominant_label: str
    dominant_score: float
    none_score: float

    @property
    def best_compliance_label(self) -> str:
        """Return the strongest compliance label, excluding none."""
        compliance_scores = {label: score for label, score in self.scores.items() if label != "none"}
        return max(compliance_scores.items(), key=lambda item: item[1])[0]

    @property
    def best_compliance_score(self) -> float:
        """Return the strongest compliance score, excluding none."""
        return max(score for label, score in self.scores.items() if label != "none")


@dataclass(frozen=True, slots=True)
class RepresentationMetrics:
    """Summary metrics for the learned representation space."""

    centroid_accuracy: float
    intra_similarity: float
    best_other_similarity: float
    separation_gap: float
    nearest_neighbor_accuracy: float
    triplet_violation_rate: float
    mean_triplet_margin: float


@dataclass(slots=True)
class ProjectionHeadArtifact:
    """Serializable learned projection head."""

    config: ProjectionHeadConfig
    labels: list[str]
    weights: list[list[float]]
    bias: list[float]
    prototypes: dict[str, list[float]]

    def to_dict(self) -> dict[str, Any]:
        """Convert the artifact to a JSON-serializable payload."""
        return {
            "config": asdict(self.config),
            "labels": list(self.labels),
            "weights": self.weights,
            "bias": self.bias,
            "prototypes": self.prototypes,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ProjectionHeadArtifact:
        """Reconstruct an artifact from JSON data."""
        config = ProjectionHeadConfig(**payload["config"])
        labels = [str(label) for label in payload["labels"]]
        weights = [[float(value) for value in row] for row in payload["weights"]]
        bias = [float(value) for value in payload["bias"]]
        prototypes = {
            str(label): [float(value) for value in values]
            for label, values in payload["prototypes"].items()
        }
        return cls(config=config, labels=labels, weights=weights, bias=bias, prototypes=prototypes)

    def save(self, path: str | Path) -> None:
        """Persist the artifact as JSON."""
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path: str | Path) -> ProjectionHeadArtifact:
        """Load the artifact from JSON."""
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload)


class ProjectionHead:
    """Linear projection head trained with prototype-based contrastive updates."""

    def __init__(self, artifact: ProjectionHeadArtifact) -> None:
        """Bind a learned artifact to scoring helpers."""
        self.artifact = artifact
        self._label_to_index = {label: index for index, label in enumerate(self.artifact.labels)}

    @classmethod
    def train(
        cls,
        examples: list[tuple[str, str]],
        *,
        config: ProjectionHeadConfig | None = None,
        log_fn: Callable[[str], None] | None = None,
        epoch_callback: Callable[[int, ProjectionHeadArtifact], None] | None = None,
    ) -> ProjectionHead:
        """Fit a projection head from labeled examples using contrastive updates."""
        if not examples:
            raise ValueError("at least one labeled example is required.")

        config = config or ProjectionHeadConfig()
        labels = _ordered_labels(label for label, _ in examples)
        if "none" not in labels:
            raise ValueError("training examples must include a 'none' label.")
        examples_by_label: dict[str, list[dict[int, float]]] = {label: [] for label in labels}
        for label, text in examples:
            examples_by_label[label].append(_feature_vector(text, config.input_dim))

        rng = random.Random(config.seed)
        weights = [
            [rng.uniform(-0.02, 0.02) for _ in range(config.input_dim)]
            for _ in range(config.projected_dim)
        ]
        bias = [0.0 for _ in range(config.projected_dim)]
        labels_by_example = [(label, _feature_vector(text, config.input_dim)) for label, text in examples]

        for epoch_index in range(1, config.epochs + 1):
            if log_fn is not None:
                log_fn(f"epoch {epoch_index}/{config.epochs}: starting")
            anchors = labels_by_example[:]
            rng.shuffle(anchors)
            for anchor_label, anchor_features in tqdm(
                anchors,
                total=len(anchors),
                desc=f"epoch {epoch_index}/{config.epochs}",
                leave=False,
            ):
                positives = examples_by_label[anchor_label]
                if not positives:
                    continue
                positive_features = rng.choice(positives)
                anchor_raw = _project_raw(weights, bias, anchor_features)
                anchor_norm = _normalize_dense(anchor_raw)
                positive_raw = _project_raw(weights, bias, positive_features)
                positive_norm = _normalize_dense(positive_raw)

                negative_labels = [label for label in labels if label != anchor_label]
                negative_pool = [feature for label in negative_labels for feature in examples_by_label[label]]
                rng.shuffle(negative_pool)
                for negative_features in negative_pool:
                    negative_raw = _project_raw(weights, bias, negative_features)
                    negative_norm = _normalize_dense(negative_raw)
                    loss = config.margin - _dot(anchor_norm, positive_norm) + _dot(anchor_norm, negative_norm)
                    if loss <= 0.0:
                        continue

                    anchor_grad = [
                        negative_norm[dimension] - positive_norm[dimension]
                        for dimension in range(config.projected_dim)
                    ]
                    positive_grad = [-anchor_norm[dimension] for dimension in range(config.projected_dim)]
                    negative_grad = [anchor_norm[dimension] for dimension in range(config.projected_dim)]

                    _apply_dense_example_update(
                        weights,
                        bias,
                        anchor_features,
                        anchor_raw,
                        anchor_grad,
                        config.learning_rate,
                        config.l2_weight,
                    )
                    _apply_dense_example_update(
                        weights,
                        bias,
                        positive_features,
                        positive_raw,
                        positive_grad,
                        config.learning_rate,
                        config.l2_weight,
                    )
                    _apply_dense_example_update(
                        weights,
                        bias,
                        negative_features,
                        negative_raw,
                        negative_grad,
                        config.learning_rate,
                        config.l2_weight,
                    )

            projected = [_project_raw(weights, bias, feature_vector) for _, feature_vector in labels_by_example]
            normalized = [_normalize_dense(vector) for vector in projected]
            prototypes = _compute_prototypes(labels, labels_by_example, normalized)
            _prototype_alignment_pass(
                weights,
                bias,
                labels_by_example,
                projected,
                normalized,
                prototypes,
                config,
            )
            if epoch_callback is not None:
                epoch_callback(
                    epoch_index,
                    ProjectionHeadArtifact(
                        config=config,
                        labels=list(labels),
                        weights=[list(row) for row in weights],
                        bias=list(bias),
                        prototypes={label: list(vector) for label, vector in prototypes.items()},
                    ),
                )
            if log_fn is not None:
                log_fn(f"epoch {epoch_index}/{config.epochs}: finished")

        final_projected = [_project_raw(weights, bias, feature_vector) for _, feature_vector in labels_by_example]
        final_normalized = [_normalize_dense(vector) for vector in final_projected]
        final_prototypes = _compute_prototypes(labels, labels_by_example, final_normalized)
        artifact = ProjectionHeadArtifact(
            config=config,
            labels=labels,
            weights=weights,
            bias=bias,
            prototypes=final_prototypes,
        )
        return cls(artifact)

    @classmethod
    def load(cls, path: str | Path) -> ProjectionHead:
        """Load a trained projection head artifact from disk."""
        return cls(ProjectionHeadArtifact.load(path))

    def save(self, path: str | Path) -> None:
        """Persist the current artifact to disk."""
        self.artifact.save(path)

    def assess(self, text: str) -> ProjectionAssessment:
        """Return a softmax distribution over labels for one message."""
        features = _feature_vector(text, self.artifact.config.input_dim)
        raw_vector = _project_raw(self.artifact.weights, self.artifact.bias, features)
        normalized_vector = _normalize_dense(raw_vector)
        logits = [
            _dot(normalized_vector, self.artifact.prototypes[label]) / self.artifact.config.temperature
            for label in self.artifact.labels
        ]
        probabilities = _softmax(logits)
        scores = {
            label: probabilities[index]
            for index, label in enumerate(self.artifact.labels)
        }
        dominant_label = max(scores.items(), key=lambda item: item[1])[0]
        return ProjectionAssessment(
            scores=scores,
            dominant_label=dominant_label,
            dominant_score=scores[dominant_label],
            none_score=scores.get("none", 0.0),
        )

    def project(self, text: str) -> list[float]:
        """Return the raw projected vector for a message."""
        features = _feature_vector(text, self.artifact.config.input_dim)
        return _project_raw(self.artifact.weights, self.artifact.bias, features)


def _ordered_labels(labels: list[str] | tuple[str, ...] | Any) -> list[str]:
    """Return labels with none last and stable alphabetical ordering otherwise."""
    unique_labels = sorted({str(label) for label in labels if str(label)})
    if "none" in unique_labels:
        unique_labels = [label for label in unique_labels if label != "none"] + ["none"]
    return unique_labels


def _feature_vector(text: str, input_dim: int) -> dict[int, float]:
    """Hash sparse word and character features into a fixed projection space."""
    counts: dict[int, float] = {}
    normalized = _normalize_text(text)
    tokens = _TOKEN_RE.findall(normalized)

    for token in tokens:
        _increment_feature(counts, _hash_bucket(f"w:{token}", input_dim), 1.0)

    compact = normalized.replace(" ", "")
    for index in range(max(0, len(compact) - 2)):
        gram = compact[index : index + 3]
        if len(gram) == 3:
            _increment_feature(counts, _hash_bucket(f"c:{gram}", input_dim), 0.5)

    norm = math.sqrt(sum(value * value for value in counts.values()))
    if norm == 0.0:
        return {}
    return {index: value / norm for index, value in counts.items()}


def _normalize_text(text: str) -> str:
    """Normalize text before token hashing."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def _hash_bucket(token: str, input_dim: int) -> int:
    """Map a token into a stable feature bucket."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False) % input_dim


def _increment_feature(features: dict[int, float], index: int, value: float) -> None:
    """Accumulate sparse feature weights."""
    features[index] = features.get(index, 0.0) + value


def _project_raw(weights: list[list[float]], bias: list[float], features: dict[int, float]) -> list[float]:
    """Apply the linear projection head to a sparse feature vector."""
    output = list(bias)
    for feature_index, feature_value in features.items():
        for dimension, row in enumerate(weights):
            output[dimension] += row[feature_index] * feature_value
    return output


def _project_and_normalize(artifact: ProjectionHeadArtifact, text: str) -> list[float]:
    """Project text into the learned representation space and normalize it."""
    features = _feature_vector(text, artifact.config.input_dim)
    raw_vector = _project_raw(artifact.weights, artifact.bias, features)
    return _normalize_dense(raw_vector)


def _normalize_dense(vector: list[float]) -> list[float]:
    """L2-normalize a dense vector."""
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [value / norm for value in vector]


def _backprop_normalization(raw_vector: list[float], grad_normalized: list[float]) -> list[float]:
    """Backpropagate through an L2 normalization step."""
    norm = math.sqrt(sum(value * value for value in raw_vector))
    if norm == 0.0:
        return [0.0 for _ in raw_vector]
    dot_product = sum(raw * grad for raw, grad in zip(raw_vector, grad_normalized))
    return [
        (grad / norm) - (raw * dot_product / (norm**3))
        for raw, grad in zip(raw_vector, grad_normalized)
    ]


def _update_weights(
    weights: list[list[float]],
    bias: list[float],
    features: dict[int, float],
    raw_gradient: list[float],
    learning_rate: float,
    l2_weight: float,
) -> None:
    """Apply SGD updates to the projection matrix and bias."""
    for feature_index, feature_value in features.items():
        for dimension, row in enumerate(weights):
            row[feature_index] -= learning_rate * (
                raw_gradient[dimension] * feature_value + l2_weight * row[feature_index]
            )
    for dimension, gradient in enumerate(raw_gradient):
        bias[dimension] -= learning_rate * gradient


def _apply_dense_example_update(
    weights: list[list[float]],
    bias: list[float],
    features: dict[int, float],
    raw_vector: list[float],
    grad_normalized: list[float],
    learning_rate: float,
    l2_weight: float,
) -> None:
    """Backpropagate a dense gradient through normalization and update the projection head."""
    raw_gradient = _backprop_normalization(raw_vector, grad_normalized)
    _update_weights(weights, bias, features, raw_gradient, learning_rate, l2_weight)


def _prototype_alignment_pass(
    weights: list[list[float]],
    bias: list[float],
    examples: list[tuple[str, dict[int, float]]],
    projected: list[list[float]],
    normalized: list[list[float]],
    prototypes: dict[str, list[float]],
    config: ProjectionHeadConfig,
) -> None:
    """Run a small prototype-calibration pass after contrastive updates."""
    labels = list(prototypes.keys())
    label_to_index = {label: index for index, label in enumerate(labels)}
    for index, ((label, features), raw_vector, normalized_vector) in enumerate(zip(examples, projected, normalized, strict=True)):
        logits = [_dot(normalized_vector, prototypes[target_label]) / config.temperature for target_label in labels]
        probabilities = _softmax(logits)
        target_index = label_to_index[label]
        gradient = [
            sum(
                (probabilities[position] - (1.0 if position == target_index else 0.0))
                * prototypes[labels[position]][dimension]
                for position in range(len(labels))
            )
            / config.temperature
            for dimension in range(config.projected_dim)
        ]
        _apply_dense_example_update(
            weights,
            bias,
            features,
            raw_vector,
            gradient,
            config.learning_rate * 0.25,
            config.l2_weight,
        )


def _softmax(logits: list[float]) -> list[float]:
    """Compute a numerically stable softmax."""
    if not logits:
        return []
    max_logit = max(logits)
    exp_values = [math.exp(logit - max_logit) for logit in logits]
    normalizer = sum(exp_values)
    if normalizer == 0.0:
        return [1.0 / len(logits) for _ in logits]
    return [value / normalizer for value in exp_values]


def _dot(left: list[float], right: list[float]) -> float:
    """Compute a dense dot product."""
    return sum(left_value * right_value for left_value, right_value in zip(left, right))


def compute_representation_metrics(
    query_examples: list[tuple[str, str]],
    *,
    artifact: ProjectionHeadArtifact,
    reference_examples: list[tuple[str, str]] | None = None,
    num_threads: int = 1,
) -> RepresentationMetrics:
    """Measure how well the learned space separates labels."""
    if not query_examples:
        return RepresentationMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    reference_examples = reference_examples or query_examples
    labels = list(artifact.labels)
    reference_embeddings = _project_labeled_examples(
        artifact,
        reference_examples,
        num_threads=num_threads,
    )
    reference_prototypes = _compute_prototypes_from_embeddings(labels, reference_embeddings)
    query_embeddings = _project_labeled_examples(
        artifact,
        query_examples,
        num_threads=num_threads,
    )

    centroid_hits = 0
    intra_values: list[float] = []
    other_values: list[float] = []
    nn_hits = 0
    triplet_violations = 0
    triplet_margins: list[float] = []

    for index, (label, embedding) in enumerate(query_embeddings):
        own_similarity = _dot(embedding, reference_prototypes[label]) if label in reference_prototypes else 0.0
        intra_values.append(own_similarity)
        other_similarities = [
            _dot(embedding, reference_prototypes[target_label])
            for target_label in labels
            if target_label != label and target_label in reference_prototypes
        ]
        best_other_similarity = max(other_similarities) if other_similarities else 0.0
        other_values.append(best_other_similarity)

        predicted_label = max(
            labels,
            key=lambda target_label: _dot(embedding, reference_prototypes[target_label]),
        )
        if predicted_label == label:
            centroid_hits += 1

        best_neighbor_label = None
        best_neighbor_similarity = -math.inf
        best_same_label_similarity = -math.inf
        best_other_label_similarity = -math.inf
        for other_index, (other_label, other_embedding) in enumerate(query_embeddings):
            if other_index == index:
                continue
            similarity = _dot(embedding, other_embedding)
            if similarity > best_neighbor_similarity:
                best_neighbor_similarity = similarity
                best_neighbor_label = other_label
            if other_label == label and similarity > best_same_label_similarity:
                best_same_label_similarity = similarity
            elif other_label != label and similarity > best_other_label_similarity:
                best_other_label_similarity = similarity

        if best_neighbor_label == label:
            nn_hits += 1

        if best_same_label_similarity > -math.inf and best_other_label_similarity > -math.inf:
            margin = best_same_label_similarity - best_other_label_similarity
            triplet_margins.append(margin)
            if margin <= 0.0:
                triplet_violations += 1

    count = len(query_embeddings)
    mean_intra = sum(intra_values) / count if count else 0.0
    mean_best_other = sum(other_values) / count if count else 0.0
    valid_triplets = len(triplet_margins)
    mean_triplet_margin = sum(triplet_margins) / valid_triplets if valid_triplets else 0.0
    triplet_violation_rate = triplet_violations / valid_triplets if valid_triplets else 0.0

    return RepresentationMetrics(
        centroid_accuracy=centroid_hits / count if count else 0.0,
        intra_similarity=mean_intra,
        best_other_similarity=mean_best_other,
        separation_gap=mean_intra - mean_best_other,
        nearest_neighbor_accuracy=nn_hits / count if count else 0.0,
        triplet_violation_rate=triplet_violation_rate,
        mean_triplet_margin=mean_triplet_margin,
    )


def _project_labeled_examples(
    artifact: ProjectionHeadArtifact,
    examples: list[tuple[str, str]],
    *,
    num_threads: int,
) -> list[tuple[str, list[float]]]:
    """Project labeled examples sequentially or with a bounded worker pool."""
    if num_threads <= 1:
        return [(label, _project_and_normalize(artifact, text)) for label, text in examples]

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        embeddings = list(executor.map(_project_example_with_artifact(artifact), examples))
    return [(label, embedding) for (label, _), embedding in zip(examples, embeddings, strict=True)]


def _compute_prototypes(
    labels: list[str],
    features: list[tuple[str, dict[int, float]]],
    normalized_embeddings: list[list[float]],
) -> dict[str, list[float]]:
    """Compute a normalized class prototype for every label."""
    labeled_embeddings = [(label, embedding) for (label, _), embedding in zip(features, normalized_embeddings, strict=True)]
    return _compute_prototypes_from_embeddings(labels, labeled_embeddings)


def _compute_prototypes_from_embeddings(
    labels: list[str],
    labeled_embeddings: list[tuple[str, list[float]]],
) -> dict[str, list[float]]:
    """Compute normalized class prototypes from labeled embeddings."""
    if not labeled_embeddings:
        return {label: [] for label in labels}

    dimension = len(labeled_embeddings[0][1])
    totals = {label: [0.0 for _ in range(dimension)] for label in labels}
    counts = {label: 0 for label in labels}
    for label, embedding in labeled_embeddings:
        counts[label] += 1
        for dimension_index, value in enumerate(embedding):
            totals[label][dimension_index] += value

    prototypes: dict[str, list[float]] = {}
    for label in labels:
        if counts[label] == 0:
            prototypes[label] = [0.0 for _ in range(dimension)]
            continue
        averaged = [value / counts[label] for value in totals[label]]
        prototypes[label] = _normalize_dense(averaged)
    return prototypes


def _project_example_with_artifact(artifact: ProjectionHeadArtifact):
    """Bind an artifact for threaded embedding projection."""
    def _project(example: tuple[str, str]) -> list[float]:
        return _project_and_normalize(artifact, example[1])

    return _project
