"""Utilities for clusterwise interval regression and out-of-sample assignment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd
import torch
from torch import Tensor


def initialize_balanced_assignments(
    dates: Sequence[pd.Timestamp],
    num_clusters: int,
    seed: int,
) -> dict[pd.Timestamp, int]:
    """Create a reproducible random partition with no empty cluster."""

    if num_clusters < 2:
        raise ValueError("num_clusters must be at least 2")
    if len(dates) < num_clusters:
        raise ValueError("number of dates must be at least num_clusters")
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(len(dates), generator=generator).tolist()
    labels = torch.arange(len(dates)).remainder(num_clusters)
    assignments: dict[pd.Timestamp, int] = {}
    for label_index, date_index in enumerate(permutation):
        assignments[pd.Timestamp(dates[date_index])] = int(labels[label_index])
    return assignments


def labels_for_dates(
    dates: Sequence[pd.Timestamp],
    assignments: Mapping[pd.Timestamp, int],
    device: torch.device | None = None,
) -> Tensor:
    """Return assignment labels in the same order as ``dates``."""

    labels = [assignments[pd.Timestamp(date)] for date in dates]
    return torch.tensor(labels, dtype=torch.long, device=device)


def select_candidate_bounds(candidate_bounds: Tensor, cluster_ids: Tensor) -> Tensor:
    """Select one candidate interval per sample."""

    if candidate_bounds.ndim != 3 or candidate_bounds.shape[-1] != 2:
        raise ValueError("candidate_bounds must have shape (batch, clusters, 2)")
    cluster_ids = cluster_ids.to(candidate_bounds.device, dtype=torch.long)
    if cluster_ids.ndim != 1 or cluster_ids.shape[0] != candidate_bounds.shape[0]:
        raise ValueError("cluster_ids must have shape (batch,)")
    batch_indices = torch.arange(candidate_bounds.shape[0], device=candidate_bounds.device)
    return candidate_bounds[batch_indices, cluster_ids]


def repair_empty_clusters(residuals: Tensor, labels: Tensor, num_clusters: int) -> Tensor:
    """Move high-residual samples from populated clusters into empty clusters."""

    repaired = labels.clone()
    for empty_cluster in range(num_clusters):
        if torch.any(repaired == empty_cluster):
            continue
        counts = torch.bincount(repaired, minlength=num_clusters)
        donor_mask = counts[repaired] > 1
        donor_indices = torch.nonzero(donor_mask, as_tuple=False).squeeze(1)
        if donor_indices.numel() == 0:
            raise RuntimeError("cannot repair empty cluster without emptying another cluster")
        assigned_residual = residuals[
            donor_indices,
            repaired[donor_indices],
        ]
        moved_index = donor_indices[torch.argmax(assigned_residual)]
        repaired[moved_index] = empty_cluster
    return repaired


def residual_assignments(
    candidate_centers: Tensor,
    candidate_half_ranges: Tensor,
    targets: Tensor,
) -> tuple[Tensor, Tensor]:
    """Assign each sample to the model minimizing center-plus-range SSE."""

    target_centers = targets.mean(dim=1, keepdim=True)
    target_half_ranges = 0.5 * (targets[:, 1] - targets[:, 0]).unsqueeze(1)
    residuals = (candidate_centers - target_centers).pow(2) + (
        candidate_half_ranges - target_half_ranges
    ).pow(2)
    return residuals.argmin(dim=1), residuals


def build_knn_state(
    embeddings: Tensor,
    labels: Tensor,
    neighbors: int,
) -> dict[str, Tensor | int]:
    """Build a standardized embedding memory for out-of-sample cluster choice."""

    embeddings = embeddings.detach().cpu().float()
    labels = labels.detach().cpu().long()
    mean = embeddings.mean(dim=0)
    std = embeddings.std(dim=0, unbiased=False).clamp_min(1e-8)
    return {
        "embeddings": embeddings,
        "labels": labels,
        "embedding_mean": mean,
        "embedding_std": std,
        "neighbors": min(int(neighbors), int(labels.numel())),
    }


def knn_cluster_ids(
    query_embeddings: Tensor,
    state: Mapping[str, Tensor | int],
    num_clusters: int,
) -> Tensor:
    """Choose clusters by majority vote among nearest training embeddings."""

    device = query_embeddings.device
    references = torch.as_tensor(state["embeddings"], device=device)
    labels = torch.as_tensor(state["labels"], device=device, dtype=torch.long)
    mean = torch.as_tensor(state["embedding_mean"], device=device)
    std = torch.as_tensor(state["embedding_std"], device=device).clamp_min(1e-8)
    neighbors = min(int(state["neighbors"]), int(labels.numel()))
    standardized_queries = (query_embeddings - mean) / std
    standardized_references = (references - mean) / std
    nearest = torch.cdist(standardized_queries, standardized_references).topk(
        neighbors, largest=False
    ).indices
    neighbor_labels = labels[nearest]
    votes = torch.nn.functional.one_hot(
        neighbor_labels, num_classes=num_clusters
    ).sum(dim=1)
    return votes.argmax(dim=1)


def linear_gate_cluster_ids(
    query_embeddings: Tensor,
    state: Mapping[str, Tensor | int | str],
    num_clusters: int,
) -> Tensor:
    """Choose clusters with a frozen standardized linear classifier."""

    if state.get("gate_type") != "linear":
        raise ValueError("clusterwise gate state is not a linear gate")
    if int(state["num_clusters"]) != num_clusters:
        raise ValueError("clusterwise gate cluster count does not match the model")

    device = query_embeddings.device
    mean = torch.as_tensor(state["embedding_mean"], device=device)
    std = torch.as_tensor(state["embedding_std"], device=device).clamp_min(1e-8)
    weight = torch.as_tensor(state["weight"], device=device)
    bias = torch.as_tensor(state["bias"], device=device)
    standardized = (query_embeddings - mean) / std
    logits = torch.nn.functional.linear(standardized, weight, bias)
    return logits.argmax(dim=1)


def gate_logits_cluster_ids(
    logits: Tensor,
    num_clusters: int,
    binary_threshold: float = 0.5,
) -> Tensor:
    """Choose experts from learned gate logits with an optional binary threshold."""

    if logits.ndim != 2 or logits.shape[1] != num_clusters:
        raise ValueError("gate logits must have shape (batch, num_clusters)")
    if not 0 <= binary_threshold <= 1:
        raise ValueError("binary gate threshold must be between 0 and 1")
    if num_clusters != 2:
        return logits.argmax(dim=1)
    expert_one_probability = torch.softmax(logits, dim=1)[:, 1]
    return (expert_one_probability >= binary_threshold).long()
