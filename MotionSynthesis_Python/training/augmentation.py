"""Data augmentation: speed variants (SLERP) and bone noise injection.
"""
import torch
import torch.nn.functional as F
import numpy as np

MAX_BONES = 100


def inject_bone_noise(bone_matrices, sigma=0.01, num_bones=100):
    """Jitter bone rotations by Gaussian noise, then re-orthogonalise via SVD.

    bone_matrices is (B, T, num_bones*16) flattened 4x4 transforms; sigma is the
    noise std (0.01 ~= 0.6 deg). Returns the same shape with valid rotations.
    Unused bone slots (all zeros) stay zero.
    """
    if sigma <= 0:
        return bone_matrices
    B, T, F_ = bone_matrices.shape
    mat = bone_matrices.view(B, T, num_bones, 4, 4).clone()
    rot = mat[:, :, :, :3, :3]
    noise = torch.randn_like(rot) * sigma
    rot_noisy = rot + noise
    U, _, Vh = torch.linalg.svd(rot_noisy)
    # Flip the sign where det < 0 so that U @ Vh stays a proper rotation (det +1)
    # instead of a reflection after the SVD projection.
    det = torch.det(U @ Vh)
    sign = det.sign().unsqueeze(-1).unsqueeze(-1)
    U = U * sign
    # A character with fewer than num_bones bones leaves the other slots zero. Noise
    # alone would turn each of them into a random rotation, so they are left out.
    is_used = rot.abs().amax(dim=(-2, -1), keepdim=True) > 0
    mat[:, :, :, :3, :3] = torch.where(is_used, U @ Vh, rot)
    return mat.view(B, T, F_)


# Quaternion helpers for SLERP-aware resampling

def _rotation_matrix_to_quaternion(R):
    """Convert (*, 3, 3) rotation matrices to (*, 4) quaternions [w,x,y,z]."""
    batch_shape = R.shape[:-2]
    R = R.reshape(-1, 3, 3)
    N = R.shape[0]
    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    q = torch.zeros(N, 4, dtype=R.dtype, device=R.device)

    s = torch.sqrt(torch.clamp(trace + 1.0, min=1e-10)) * 2
    mask = trace > 0
    q[mask, 0] = s[mask] / 4
    q[mask, 1] = (R[mask, 2, 1] - R[mask, 1, 2]) / s[mask]
    q[mask, 2] = (R[mask, 0, 2] - R[mask, 2, 0]) / s[mask]
    q[mask, 3] = (R[mask, 1, 0] - R[mask, 0, 1]) / s[mask]

    mask2 = (~mask) & (R[:, 0, 0] > R[:, 1, 1]) & (R[:, 0, 0] > R[:, 2, 2])
    s2 = torch.sqrt(torch.clamp(1.0 + R[mask2, 0, 0] - R[mask2, 1, 1] - R[mask2, 2, 2], min=1e-10)) * 2
    q[mask2, 0] = (R[mask2, 2, 1] - R[mask2, 1, 2]) / s2
    q[mask2, 1] = s2 / 4
    q[mask2, 2] = (R[mask2, 0, 1] + R[mask2, 1, 0]) / s2
    q[mask2, 3] = (R[mask2, 0, 2] + R[mask2, 2, 0]) / s2

    mask3 = (~mask) & (~mask2) & (R[:, 1, 1] > R[:, 2, 2])
    s3 = torch.sqrt(torch.clamp(1.0 + R[mask3, 1, 1] - R[mask3, 0, 0] - R[mask3, 2, 2], min=1e-10)) * 2
    q[mask3, 0] = (R[mask3, 0, 2] - R[mask3, 2, 0]) / s3
    q[mask3, 1] = (R[mask3, 0, 1] + R[mask3, 1, 0]) / s3
    q[mask3, 2] = s3 / 4
    q[mask3, 3] = (R[mask3, 1, 2] + R[mask3, 2, 1]) / s3

    mask4 = (~mask) & (~mask2) & (~mask3)
    s4 = torch.sqrt(torch.clamp(1.0 + R[mask4, 2, 2] - R[mask4, 0, 0] - R[mask4, 1, 1], min=1e-10)) * 2
    q[mask4, 0] = (R[mask4, 1, 0] - R[mask4, 0, 1]) / s4
    q[mask4, 1] = (R[mask4, 0, 2] + R[mask4, 2, 0]) / s4
    q[mask4, 2] = (R[mask4, 1, 2] + R[mask4, 2, 1]) / s4
    q[mask4, 3] = s4 / 4

    q = q / (q.norm(dim=-1, keepdim=True) + 1e-10)
    return q.reshape(*batch_shape, 4)


def _quaternion_to_rotation_matrix(q):
    """Convert (*, 4) quaternions [w,x,y,z] to (*, 3, 3) rotation matrices."""
    batch_shape = q.shape[:-1]
    q = q.reshape(-1, 4)
    q = q / (q.norm(dim=-1, keepdim=True) + 1e-10)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.stack([
        1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y),
        2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x),
        2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y),
    ], dim=-1).reshape(-1, 3, 3)
    return R.reshape(*batch_shape, 3, 3)


def _slerp_quaternion(q0, q1, t):
    """SLERP between quaternions with shortest-path and nlerp fallback."""
    dot = (q0 * q1).sum(dim=-1, keepdim=True)
    # Negate q1 when the dot is negative so that SLERP takes the shorter arc
    # (q and -q are the same rotation, so this flip is always safe).
    q1 = torch.where(dot < 0, -q1, q1)
    dot = dot.abs().clamp(max=1.0)
    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    # Near-parallel quaternions drive sin(theta) -> 0, so fall back to a linear
    # blend to avoid dividing by (almost) zero just below.
    small = sin_theta.abs() < 1e-6
    s0 = torch.sin((1.0 - t) * theta) / (sin_theta + 1e-10)
    s1 = torch.sin(t * theta) / (sin_theta + 1e-10)
    s0 = torch.where(small, 1.0 - t, s0)
    s1 = torch.where(small, t, s1)
    result = s0 * q0 + s1 * q1
    return result / (result.norm(dim=-1, keepdim=True) + 1e-10)


def _resample_tensor(t, new_len):
    """Resample a (T, ...) tensor to (new_len, ...) via linear interpolation."""
    if t.shape[0] == new_len:
        return t
    orig_shape = t.shape
    T = orig_shape[0]
    flat = t.reshape(T, -1).T.unsqueeze(0).float()
    resampled = F.interpolate(flat, size=new_len, mode="linear", align_corners=True)
    resampled = resampled.squeeze(0).T
    return resampled.reshape(new_len, *orig_shape[1:]).to(t.dtype)


def _resample_bones_slerp(bones, new_len):
    """Resample bone matrices (T, 1600) using SLERP for rotations.

    Parameters
    ----------
    bones   : (T, 1600) - 100 bones x 16 (flattened 4x4, row-major)
    new_len : int

    Returns
    -------
    (new_len, 1600) tensor
    """
    if bones.shape[0] == new_len:
        return bones

    T = bones.shape[0]
    bones_f = bones.float()
    mats = bones_f.reshape(T, MAX_BONES, 4, 4)
    rotations = mats[:, :, :3, :3]
    translations = mats[:, :, :3, 3]
    bottom_row = mats[:, :, 3:, :]

    quats = _rotation_matrix_to_quaternion(rotations)  # (T, 100, 4)

    # Ensure quaternion continuity (no sign flips between consecutive frames)
    for i in range(1, T):
        dot = (quats[i] * quats[i - 1]).sum(dim=-1)  # (100,)
        flip = dot < 0
        quats[i][flip] = -quats[i][flip]

    orig_times = torch.linspace(0, 1, T, device=bones.device)
    new_times = torch.linspace(0, 1, new_len, device=bones.device)

    new_quats = torch.zeros(new_len, MAX_BONES, 4, device=bones.device)
    for i in range(new_len):
        t_val = new_times[i].item()
        idx = t_val * (T - 1)
        idx0 = min(int(idx), T - 2)
        idx1 = idx0 + 1
        frac = idx - idx0
        frac_t = torch.tensor(frac, device=bones.device).float()
        new_quats[i] = _slerp_quaternion(quats[idx0], quats[idx1], frac_t)

    new_rotations = _quaternion_to_rotation_matrix(new_quats)

    trans_flat = translations.permute(1, 2, 0).reshape(MAX_BONES * 3, T).unsqueeze(0)
    new_trans = F.interpolate(trans_flat, size=new_len, mode="linear", align_corners=True)
    new_trans = new_trans.squeeze(0).reshape(MAX_BONES, 3, new_len).permute(2, 0, 1)

    bottom_flat = bottom_row[:, :, 0, :].permute(1, 2, 0).reshape(MAX_BONES * 4, T).unsqueeze(0)
    new_bottom = F.interpolate(bottom_flat, size=new_len, mode="linear", align_corners=True)
    new_bottom = new_bottom.squeeze(0).reshape(MAX_BONES, 4, new_len).permute(2, 0, 1).unsqueeze(2)

    new_mats = torch.zeros(new_len, MAX_BONES, 4, 4, device=bones.device)
    new_mats[:, :, :3, :3] = new_rotations
    new_mats[:, :, :3, 3] = new_trans
    new_mats[:, :, 3:, :] = new_bottom

    return new_mats.reshape(new_len, -1).to(bones.dtype)


# Public augmentation API

def augment_speed_variants(animations, speed_factors=(0.8, 1.2)):
    """Create speed-augmented copies of Animation objects via SLERP resampling.

    Parameters
    ----------
    animations : list[Animation]
    speed_factors : tuple of floats

    Returns
    -------
    list[Animation] - originals + augmented variants
    """
    from data.datasets import Animation
    augmented = list(animations)
    for anim in animations:
        T = anim.bones_matrices.shape[0]
        for factor in speed_factors:
            new_len = max(2, int(round(T * factor)))
            if new_len == T:
                continue
            new_bones = _resample_bones_slerp(anim.bones_matrices, new_len)
            new_mesh = _resample_tensor(anim.mesh_data, new_len)
            augmented.append(Animation(
                new_bones, new_mesh, anim.Avg_mesh,
                character_name=anim.character_name,
                action_name=anim.action_name,
                rest_pose=anim.rest_pose,
            ))
    return augmented


def augment_speed_variants_category(animations, speed_factors=(0.8, 1.2)):
    """Create speed-augmented copies of AnimationCategory objects.

    Parameters
    ----------
    animations : list[AnimationCategory]
    speed_factors : tuple of floats

    Returns
    -------
    list[AnimationCategory] - originals + augmented variants
    """
    from data.datasets import AnimationCategory
    augmented = list(animations)
    for anim in animations:
        T = anim.bones_matrices.shape[0]
        for factor in speed_factors:
            new_len = max(2, int(round(T * factor)))
            if new_len == T:
                continue
            new_bones = _resample_bones_slerp(anim.bones_matrices, new_len)
            new_mesh = _resample_tensor(anim.mesh_data, new_len)
            augmented.append(AnimationCategory(
                new_bones, new_mesh, anim.Avg_mesh, anim.category_vector,
                character_name=anim.character_name,
                action_name=anim.action_name,
                rest_pose=anim.rest_pose,
            ))
    return augmented
