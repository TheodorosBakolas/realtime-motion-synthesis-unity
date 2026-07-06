using System;
using UnityEngine;
using Unity.InferenceEngine;

/// <summary>
/// Utility class for loading latent vectors from .bytes files exported by
/// export_unity.py. Format: [ndim:i32][dims:i32xN][data:f32 row-major].
/// </summary>
public static class LatentVectorLoader
{
    /// <summary>
    /// Unpacks the raw header into its dimension list and a flat float payload.
    /// </summary>
    public static (int[] shape, float[] data) ParseRaw(byte[] raw)
    {
        // read the dimension header first so the exact element count is known before
        // the bulk copy; otherwise the payload length would have to be guessed.
        int offset = 0;
        int ndim = BitConverter.ToInt32(raw, offset);
        offset += 4;

        int[] shape = new int[ndim];
        int totalElements = 1;
        for (int i = 0; i < ndim; i++)
        {
            shape[i] = BitConverter.ToInt32(raw, offset);
            offset += 4;
            totalElements *= shape[i];
        }

        // BlockCopy instead of a per-float loop because the payload is already
        // little-endian row-major, so a raw byte copy is both correct and far faster.
        float[] data = new float[totalElements];
        Buffer.BlockCopy(raw, offset, data, 0, totalElements * 4);

        return (shape, data);
    }

    /// <summary>
    /// Loads a .bytes TextAsset as a Sentis TensorFloat.
    /// Supports 2D (1, F) and 3D (1, T, F) shapes.
    /// </summary>
    public static Tensor<float> LoadFromBytes(TextAsset asset)
    {
        var (shape, data) = ParseRaw(asset.bytes);

        TensorShape tensorShape;
        switch (shape.Length)
        {
            case 2:
                tensorShape = new TensorShape(shape[0], shape[1]);
                break;
            case 3:
                tensorShape = new TensorShape(shape[0], shape[1], shape[2]);
                break;
            default:
                throw new ArgumentException(
                    $"Unsupported ndim={shape.Length}. Expected 2 or 3.");
        }

        return new Tensor<float>(tensorShape, data);
    }
}
