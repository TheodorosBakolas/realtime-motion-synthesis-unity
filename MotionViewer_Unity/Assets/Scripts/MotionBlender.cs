using UnityEngine;
using Unity.InferenceEngine;
using System;

/// <summary>
/// Static utilities for blending latent vectors: per-frame SLERP plus
/// length-matching by looping the native motion cycle.
///
/// Latent clips have different lengths, so before blending two clips are matched
/// to a common length. We replay each clip's native cycle at its native pace
/// (modulo tiling) rather than time-stretching it: this keeps every frame on the
/// decoder's training manifold and avoids the vertical "bob" that stretching
/// introduces for cyclic motion.
/// </summary>
public static class MotionBlender
{
    /// <summary>
    /// SLERP between two float[] vectors. t=0 -> a, t=1 -> b.
    /// Falls back to linear interpolation when the vectors are nearly parallel.
    /// </summary>
    public static float[] Slerp(float[] a, float[] b, float t)
    {
        int len = a.Length;

        float normA = 0f, normB = 0f;
        for (int i = 0; i < len; i++)
        {
            normA += a[i] * a[i];
            normB += b[i] * b[i];
        }
        // assumes both latents are non-zero; there is no guard here, so a
        // zero vector would divide by zero. Real decoder latents are never zero.
        normA = Mathf.Sqrt(normA);
        normB = Mathf.Sqrt(normB);

        float dot = 0f;
        for (int i = 0; i < len; i++)
            dot += (a[i] / normA) * (b[i] / normB);
        dot = Mathf.Clamp(dot, -1f, 1f);

        float omega = Mathf.Acos(dot);
        float sinOmega = Mathf.Sin(omega);

        float[] result = new float[len];
        if (sinOmega < 1e-6f)
        {
            for (int i = 0; i < len; i++)
                result[i] = (1f - t) * a[i] + t * b[i];
        }
        else
        {
            float factorA = Mathf.Sin((1f - t) * omega) / sinOmega;
            float factorB = Mathf.Sin(t * omega) / sinOmega;
            for (int i = 0; i < len; i++)
                result[i] = factorA * a[i] + factorB * b[i];
        }
        return result;
    }

    /// <summary>
    /// Length-matches a latent sequence to targetLen by looping the native cycle:
    /// destination frame dst maps to native frame (dst % T).
    /// Returns input unchanged if T == targetLen; otherwise a NEW tensor (caller disposes).
    /// Input shape (B, T, F) -> (B, targetLen, F).
    /// </summary>
    public static Tensor<float> MatchLength(Tensor<float> input, int targetLen)
    {
        int B = input.shape[0];
        int T = input.shape[1];
        int F = input.shape[2];

        if (T == targetLen)
            return input;

        float[] outData = new float[B * targetLen * F];
        for (int b = 0; b < B; b++)
            for (int dst = 0; dst < targetLen; dst++)
            {
                int src = dst % T;
                for (int f = 0; f < F; f++)
                    outData[(b * targetLen + dst) * F + f] = input[b, src, f];
            }

        return new Tensor<float>(new TensorShape(B, targetLen, F), outData);
    }

    /// <summary>
    /// Blends two expanded latent tensors using per-frame SLERP. Both inputs are
    /// looped to max(T_a, T_b) frames first. Returns a new tensor (1, maxT, F);
    /// caller must dispose.
    /// </summary>
    public static Tensor<float> BlendExpanded(Tensor<float> a, Tensor<float> b, float t)
    {
        int Ta = a.shape[1];
        int Tb = b.shape[1];
        int maxT = Mathf.Max(Ta, Tb);
        int F = a.shape[2];

        bool needResizeA = Ta != maxT;
        bool needResizeB = Tb != maxT;
        Tensor<float> ra = needResizeA ? MatchLength(a, maxT) : a;
        Tensor<float> rb = needResizeB ? MatchLength(b, maxT) : b;

        float[] outData = new float[maxT * F];
        float[] frameA = new float[F];
        float[] frameB = new float[F];

        for (int frame = 0; frame < maxT; frame++)
        {
            for (int f = 0; f < F; f++)
            {
                frameA[f] = ra[0, frame, f];
                frameB[f] = rb[0, frame, f];
            }
            float[] blended = Slerp(frameA, frameB, t);
            Array.Copy(blended, 0, outData, frame * F, F);
        }

        if (needResizeA) ra.Dispose();
        if (needResizeB) rb.Dispose();

        return new Tensor<float>(new TensorShape(1, maxT, F), outData);
    }
}
