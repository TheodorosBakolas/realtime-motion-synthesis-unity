"""Geometry-aware loss functions: volume, curvature, and edge-length preservation.

All functions are standalone and operate on tensors directly.
"""
import torch


# Laplacian construction

def build_laplacian_matrix(num_vertices, faces):
    """Normalized dense Laplacian L = I - D^{-1} A, shape (V, V) float32.

    ``faces`` is (F, 3) triangle indices; edges are taken from the triangle sides.
    """
    faces = torch.as_tensor(faces, dtype=torch.long)
    start, end = faces.flatten(), faces[:, [1, 2, 0]].flatten()
    both_ways = torch.stack([torch.cat([start, end]), torch.cat([end, start])])
    # An edge shared by two triangles counts twice.
    A = torch.sparse_coo_tensor(
        both_ways, torch.ones(both_ways.shape[1]), (num_vertices, num_vertices)).to_dense()
    # +1e-6 so that an isolated vertex (degree 0) does not divide by zero here.
    D_inv = 1.0 / (A.sum(dim=1, keepdim=True) + 1e-6)
    return torch.eye(num_vertices) - D_inv * A


# Volume loss

def mesh_volume_from_faces_torch(vertices, faces, device=None):
    """Absolute volume of a closed triangle mesh via the signed-tetrahedron sum.

    vertices (V, 3) float, faces (F, 3) long -> scalar Tensor on ``device``
    (default: wherever the vertices are).
    """
    device = vertices.device if device is None else device
    vertices = vertices.to(device)
    faces = faces.to(device)
    tri = vertices[faces]                                    # (F, 3, 3)
    v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]
    cross = torch.cross(v1, v2, dim=1)
    signed = torch.einsum("ij,ij->i", v0, cross) / 6.0
    return torch.abs(signed.sum())


def compute_volume_loss_sequence(predicted_seq, faces_tensor,
                                 initial_volume, num_vertices):
    """Mean over frames of |log(volume / initial_volume)|.

    predicted_seq (T, V*3), faces_tensor (F, 3) long, initial_volume the rest-pose
    volume -> scalar loss. Working in log space keeps growth and shrinkage symmetric.
    """
    T = predicted_seq.shape[0]
    verts = predicted_seq.view(T, num_vertices, 3)
    tri = verts[:, faces_tensor]                              # (T, F, 3, 3)
    v0, v1, v2 = tri[:, :, 0], tri[:, :, 1], tri[:, :, 2]
    cross = torch.cross(v1, v2, dim=2)
    signed = torch.einsum("tfj,tfj->tf", v0, cross) / 6.0
    volumes = torch.abs(signed.sum(dim=1))
    # +1e-8 avoids log(0) if a degenerate frame collapses to zero volume.
    log_initial = torch.log(initial_volume + 1e-8)
    rel_dev = torch.log(volumes + 1e-8) - log_initial
    return torch.abs(rel_dev).mean()


# Curvature loss

def curvature_loss_sequence(predicted_TxVx3flat, target_rest_Vx3, L, n_verts):
    """Mean |log(||L x|| / ||L rest||)| over frames - a vectorized curvature term.

    predicted_TxVx3flat (T, V*3), target_rest_Vx3 (V, 3), L the (V, V) Laplacian.
    Returns a scalar loss.
    """
    device = predicted_TxVx3flat.device
    dtype = predicted_TxVx3flat.dtype
    T = predicted_TxVx3flat.shape[0]

    L = L.to(device, dtype)
    target_rest_Vx3 = target_rest_Vx3.to(device, dtype)

    # Rest curvature (computed once)
    rest_curv = L @ target_rest_Vx3              # (V, 3)
    rest_norm = rest_curv.norm(dim=1)            # (V,)
    log_rest = torch.log(rest_norm + 1e-8)       # (V,)

    # Batch all frames: reshape -> multiply -> reshape back
    verts = predicted_TxVx3flat.view(T, n_verts, 3)
    verts_flat = verts.permute(1, 0, 2).reshape(n_verts, T * 3)
    lap_flat = L @ verts_flat
    lap = lap_flat.reshape(n_verts, T, 3).permute(1, 0, 2)  # (T, V, 3)

    curv_norm = lap.norm(dim=2)                  # (T, V)
    log_curv = torch.log(curv_norm + 1e-8)       # (T, V)

    return torch.abs(log_curv - log_rest.unsqueeze(0)).mean()


# Edge-length preservation loss

def build_edges_from_faces(faces_tensor):
    """Unique undirected edges (E, 2) from triangle faces (F, 3), sorted per row."""
    e0 = faces_tensor[:, [0, 1]]
    e1 = faces_tensor[:, [1, 2]]
    e2 = faces_tensor[:, [0, 2]]
    edges = torch.cat([e0, e1, e2], dim=0)
    edges = torch.sort(edges, dim=1).values
    edges = torch.unique(edges, dim=0)
    return edges


def compute_rest_edge_lengths(rest_vertices, edges):
    """Per-edge rest lengths: rest_vertices (V, 3), edges (E, 2) -> (E,) float."""
    v0 = rest_vertices[edges[:, 0]]
    v1 = rest_vertices[edges[:, 1]]
    return torch.norm(v1 - v0, dim=1)


def compute_edge_length_loss_sequence(predicted_seq, edges, rest_edge_lengths,
                                      num_vertices):
    """Mean |log(edge_len / rest_edge_len)| over frames (vectorized).

    predicted_seq (T, V*3), edges (E, 2), rest_edge_lengths (E,) -> scalar loss.
    """
    T = predicted_seq.shape[0]
    verts = predicted_seq.view(T, num_vertices, 3)
    v0 = verts[:, edges[:, 0]]                         # (T, E, 3)
    v1 = verts[:, edges[:, 1]]                         # (T, E, 3)
    pred_lengths = torch.norm(v1 - v0, dim=2)          # (T, E)
    log_ratio = (
        torch.log(pred_lengths + 1e-8)
        - torch.log(rest_edge_lengths + 1e-8).unsqueeze(0)
    )
    return log_ratio.abs().mean()
