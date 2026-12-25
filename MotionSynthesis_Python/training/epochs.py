"""One pass over the clips, for training or for measuring a model.

The loaders give one clip at a time, because clips have different lengths.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import NamedTuple

import torch

from data.loading import MeshGeometry
from training.augmentation import inject_bone_noise
from training.losses import (
    compute_edge_length_loss_sequence,
    compute_volume_loss_sequence,
    curvature_loss_sequence,
)
from training.metrics import DistancePercentageGlobal, DistancePercentagePerFrameMean


@dataclass(frozen=True)
class LossWeights:
    """How much each loss counts in the total."""

    mse: float = 1.0
    volume: float = 0.0
    curvature: float = 0.0
    edge: float = 0.0

    def total(self, losses):
        return (self.mse * losses["mse"]
                + self.volume * losses["volume"]
                + self.curvature * losses["curv"]
                + self.edge * losses["edge"])

    def with_geometry_share(self, share):
        """The same weights, with only a share (0 to 1) of the geometry losses."""
        return LossWeights(self.mse, self.volume * share, self.curvature * share, self.edge * share)


class Clip(NamedTuple):
    """One clip on the training device. Only the Categories model has a category."""

    bones: torch.Tensor
    first_pose: torch.Tensor
    target: torch.Tensor
    average_mesh: torch.Tensor
    category: torch.Tensor | None
    action: str | None
    geometry: MeshGeometry

    @classmethod
    def from_batch(cls, batch, geometry, device):
        """``geometry`` belongs to the only action, or is a dict with one entry per action."""
        *tensors, action = batch if isinstance(geometry, dict) else (*batch, None)
        tensors = [tensor.to(device, non_blocking=True) for tensor in tensors]
        bones, first_pose, target, average_mesh = tensors[:4]
        if action is None:
            return cls(bones, first_pose, target[0], average_mesh, None, None, geometry)
        return cls(bones, first_pose, target[0], average_mesh, tensors[4], action[0], geometry[action[0]])


class EpochMetrics:
    """Collects the metrics of every clip and averages them when the epoch ends.

    The values stay on the GPU until then. Fetching each one would keep the GPU waiting.
    """

    def __init__(self):
        self._values = defaultdict(list)

    def add(self, metrics):
        for name, value in metrics.items():
            self._values[name].append(value.detach())

    def averages(self):
        return {name: sum(torch.stack(values).tolist()) / len(values)
                for name, values in self._values.items()}


def compute_losses(predicted, target, geometry, criterion, weights, geometry_in_gradient):
    """The MSE, the three geometry losses and their weighted total for one clip.

    A geometry loss with weight 0 is only measured, so it needs no gradient.
    """
    def gradient_if_used(weight):
        return torch.set_grad_enabled(geometry_in_gradient and weight != 0)

    losses = {"mse": criterion(predicted, target)}
    with gradient_if_used(weights.volume):
        losses["volume"] = compute_volume_loss_sequence(
            predicted, geometry.faces, geometry.volume, geometry.num_vertices)
    with gradient_if_used(weights.curvature):
        losses["curv"] = curvature_loss_sequence(
            predicted, geometry.rest_pose, geometry.laplacian, geometry.num_vertices)
    with gradient_if_used(weights.edge):
        losses["edge"] = compute_edge_length_loss_sequence(
            predicted, geometry.edges, geometry.edge_lengths, geometry.num_vertices)
    losses["total"] = weights.total(losses)
    return losses


def _clip_metrics(predicted, clip, losses):
    """The losses of a clip plus its distance percentages, which only serve as information."""
    with torch.no_grad():
        metrics = dict(
            losses,
            disperglobal=DistancePercentageGlobal(clip.target, predicted, clip.average_mesh),
            disperperframemean=DistancePercentagePerFrameMean(clip.target, predicted, clip.average_mesh),
        )
    if clip.action is not None:
        metrics[f"mse_{clip.action}"] = losses["mse"]
    return metrics


def _update_model(model, optimizer, loss, scaler, max_grad_norm):
    """One training step. Returns the size of the gradient before it was limited."""
    max_grad_norm = math.inf if max_grad_norm is None else max_grad_norm
    optimizer.zero_grad()
    if scaler is None:
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
    return grad_norm


def train_epoch(model, loader, criterion, optimizer, device, geometry, weights=LossWeights(), *,
                bone_noise_sigma=0.0, scaler=None, grad_clip_norm=50.0, geometry_in_gradient=True):
    """Train on every clip once.

    ``geometry`` is the MeshGeometry of the action, or a dict from action name to
    MeshGeometry for the Categories model. Returns the average metrics, and in
    "predicted" the mesh of the last clip.
    """
    model.train()
    metrics = EpochMetrics()
    use_amp = scaler is not None and "cuda" in str(device)

    for batch in loader:
        clip = Clip.from_batch(batch, geometry, device)
        clip = clip._replace(bones=inject_bone_noise(clip.bones, sigma=bone_noise_sigma))
        with torch.amp.autocast("cuda", enabled=use_amp):
            predicted = _predict(model, clip)
            losses = compute_losses(predicted, clip.target, clip.geometry, criterion, weights,
                                    geometry_in_gradient)
            clip_metrics = _clip_metrics(predicted, clip, losses)
        grad_norm = _update_model(model, optimizer, losses["total"], scaler, grad_clip_norm)
        metrics.add({**clip_metrics, "grad_norm": grad_norm})

    return {**metrics.averages(), "predicted": predicted.detach()}


def _predict(model, clip):
    """The mesh of every frame of a clip: (T, V*3)."""
    return model(clip.bones, clip.first_pose, clip.category)[0]


def _timed_predict(model, clip, device):
    """Same as :func:`_predict`, and print how long it took."""
    def wait_for_gpu():
        # GPU work runs in the background, so wait for it before reading the clock.
        if "cuda" in str(device):
            torch.cuda.synchronize()

    wait_for_gpu()
    start = time.time()
    predicted = _predict(model, clip)
    wait_for_gpu()
    elapsed = time.time() - start
    print(f"Time for Mesh generation for whole animation: {elapsed} seconds")
    print(f"Time for Mesh generation per frame: {elapsed / len(predicted)} seconds")
    return predicted


def evaluate_epoch(model, loader, criterion, device, geometry, weights=LossWeights(), *,
                   use_amp=False, print_time=False):
    """Measure the model on every clip, without training.

    ``geometry`` works as in :func:`train_epoch`. Returns the average metrics, in
    "max_vertex_l2" the largest distance of one vertex from its place, and in
    "predicted" the meshes of all clips.
    """
    model.eval()
    metrics = EpochMetrics()
    max_vertex_l2 = 0.0
    predictions = []

    with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp and "cuda" in str(device)):
        for batch in loader:
            clip = Clip.from_batch(batch, geometry, device)
            predicted = _timed_predict(model, clip, device) if print_time else _predict(model, clip)
            losses = compute_losses(predicted, clip.target, clip.geometry, criterion, weights,
                                    geometry_in_gradient=False)
            metrics.add(_clip_metrics(predicted, clip, losses))

            error = (predicted - clip.target).view(-1, clip.geometry.num_vertices, 3)
            max_vertex_l2 = max(max_vertex_l2, error.norm(dim=-1).max().item())
            predictions.append(predicted.cpu())

    return {**metrics.averages(), "max_vertex_l2": max_vertex_l2,
            "predicted": torch.cat(predictions, dim=0)}
