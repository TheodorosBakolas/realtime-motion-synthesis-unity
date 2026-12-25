"""How far a predicted clip is from the original, as a percentage (DistPer).

100% is the size of the movement itself: the distance of the original clip from its
average mesh. Clips are (T, V*3) or (T, V, 3), the average mesh has V*3 numbers.
"""
import torch


def _distances(original, predicted, average_mesh, dim=None):
    """Size of the error and size of the movement."""
    original = original.view(original.shape[0], -1, 3)
    error = original - predicted.view(original.shape)
    movement = original - average_mesh.view(1, -1, 3)
    return torch.linalg.norm(error, dim=dim), torch.linalg.norm(movement, dim=dim)


def DistancePercentageGlobal(original, predicted, average_mesh):
    """DistPer over the whole clip at once."""
    error, movement = _distances(original, predicted, average_mesh)
    # 1e-8 keeps the result finite for a clip that doesn't move at all.
    return 100.0 * error / (movement + 1e-8)


def DistancePercentagePerFrameMean(original, predicted, average_mesh):
    """DistPer of each frame, averaged over the frames."""
    error, movement = _distances(original, predicted, average_mesh, dim=(1, 2))
    return (100.0 * error / (movement + 1e-8)).mean()
