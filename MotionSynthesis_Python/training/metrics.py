"""Reconstruction quality metrics (DistPer and variants).

Standalone functions operating on tensors directly (no model instance needed).
"""
import torch


def DistPer(A_orig, A_approx, avg_mesh, device=None):
    """Frobenius-norm-based distance percentage.

    Parameters
    ----------
    A_orig   : (T, V*3) or (T, V, 3)
    A_approx : same shape as A_orig
    avg_mesh : (V*3,) or (1, V*3) or (V, 3)

    Returns
    -------
    scalar Tensor - error percentage
    """
    if device is not None:
        A_orig = A_orig.to(device)
        A_approx = A_approx.to(device)
        avg_mesh = avg_mesh.to(device)

    avg_mesh = avg_mesh.view(-1, 3) if avg_mesh.dim() <= 2 else avg_mesh[0]

    A_orig = A_orig.view(A_orig.shape[0], -1, 3)
    A_approx = A_approx.view(A_approx.shape[0], -1, 3)

    diff_oa = torch.norm(A_orig - A_approx, p="fro")
    diff_og = torch.norm(A_orig - avg_mesh, p="fro")
    return 100.0 * (diff_oa / diff_og)


def DistancePercentageGlobal(A_orig, A_approx, avg_mesh, device=None):
    """Global L2 distance percentage (single norm over the whole clip).

    Same argument shapes as :func:`DistPer`; returns a scalar Tensor.
    """
    if device is not None:
        A_orig = A_orig.to(device)
        A_approx = A_approx.to(device)
        avg_mesh = avg_mesh.to(device)

    A_orig = A_orig.view(A_orig.shape[0], -1, 3)
    A_approx = A_approx.view(A_approx.shape[0], -1, 3)
    avg_mesh = avg_mesh.view(1, -1, 3)

    numerator = torch.linalg.norm(A_orig - A_approx)
    denominator = torch.linalg.norm(A_orig - avg_mesh)
    # eps guards the ratio so that a near-static clip (denominator ~ 0) can't blow up.
    eps = 1e-8
    return 100.0 * numerator / (denominator + eps)


def DistancePercentagePerFrameMean(A_orig, A_approx, avg_mesh, device=None):
    """Per-frame L2 distance percentage, then averaged over frames.

    Same argument shapes as :func:`DistPer`; returns a scalar Tensor. This is the
    per-frame variant of :func:`DistancePercentageGlobal`.
    """
    if device is not None:
        A_orig = A_orig.to(device)
        A_approx = A_approx.to(device)
        avg_mesh = avg_mesh.to(device)

    A_orig = A_orig.view(A_orig.shape[0], -1, 3)
    A_approx = A_approx.view(A_approx.shape[0], -1, 3)
    avg_mesh = avg_mesh.view(1, -1, 3)

    frame_num = torch.linalg.norm(A_orig - A_approx, dim=(1, 2))
    frame_den = torch.linalg.norm(A_orig - avg_mesh, dim=(1, 2))
    eps = 1e-8
    return (100.0 * frame_num / (frame_den + eps)).mean()


def DistPerFast(
    A_orig,
    A_approx,
    avg_mesh,
    device=None,
    chunk_vertices=5000,
    frame_stride=1,
    max_vertices=None,
    random_vertex_sample=None,
):
    """Memory-efficient DistPer for meshes large enough that the dense form OOMs.

    Core arguments match :func:`DistPer`. The extra knobs trade accuracy for memory:
    ``chunk_vertices`` bounds peak allocation, ``frame_stride`` subsamples frames,
    ``max_vertices`` strides the vertex set, and ``random_vertex_sample`` takes a
    random subset. Returns a scalar Tensor on *device*.
    """
    with torch.no_grad():
        if device is not None:
            A_orig = A_orig.to(device, non_blocking=True).contiguous()
            A_approx = A_approx.to(device, non_blocking=True).contiguous()
            avg_mesh = avg_mesh.to(device, non_blocking=True).contiguous()
        else:
            device = A_orig.device

        # Normalize to (T, V, 3)
        if A_orig.dim() == 2:
            T, D = A_orig.shape
            V = D // 3
            A_orig = A_orig.view(T, V, 3)
            A_approx = A_approx.view(T, V, 3)
        else:
            T, V, _ = A_orig.shape

        # Normalize avg to (V, 3)
        if avg_mesh.dim() == 3:
            avg_mesh = avg_mesh[0]
        elif avg_mesh.dim() == 1:
            avg_mesh = avg_mesh.view(-1, 3)
        elif avg_mesh.dim() == 2 and avg_mesh.shape[1] != 3:
            if avg_mesh.shape[0] == 1:
                avg_mesh = avg_mesh[0]
            avg_mesh = avg_mesh.view(-1, 3)

        # Subsample frames
        if frame_stride > 1:
            A_orig = A_orig[::frame_stride]
            A_approx = A_approx[::frame_stride]
            T = A_orig.shape[0]

        # Subsample vertices
        if random_vertex_sample is not None and random_vertex_sample < V:
            idx = torch.randperm(V, device=device)[:random_vertex_sample]
            idx, _ = torch.sort(idx)
            A_orig = A_orig[:, idx, :]
            A_approx = A_approx[:, idx, :]
            avg_mesh = avg_mesh[idx, :]
            V = A_orig.shape[1]
        elif max_vertices is not None and V > max_vertices:
            stride = max(1, V // max_vertices)
            A_orig = A_orig[:, ::stride, :]
            A_approx = A_approx[:, ::stride, :]
            avg_mesh = avg_mesh[::stride, :]
            V = A_orig.shape[1]

        # Chunked accumulation
        num_sq_cpu = torch.zeros(T, dtype=torch.float32)
        den_sq_cpu = torch.zeros(T, dtype=torch.float32)

        for v0 in range(0, V, chunk_vertices):
            v1 = min(v0 + chunk_vertices, V)
            diff_oa = A_orig[:, v0:v1, :] - A_approx[:, v0:v1, :]
            diff_og = A_orig[:, v0:v1, :] - avg_mesh[v0:v1, :].unsqueeze(0)
            num_sq_cpu += (diff_oa * diff_oa).sum(dim=(1, 2)).cpu()
            den_sq_cpu += (diff_og * diff_og).sum(dim=(1, 2)).cpu()

        # clamp so that a static frame (zero denominator) stays finite after sqrt/div.
        den_sq_cpu.clamp_(min=1e-12)
        num_per_frame = torch.sqrt(num_sq_cpu)
        den_per_frame = torch.sqrt(den_sq_cpu)

        num = num_per_frame.mean().item()
        den = den_per_frame.mean().item()
        value = 100.0 * (num / (den + 1e-8))

        return torch.tensor(value, device=device)
