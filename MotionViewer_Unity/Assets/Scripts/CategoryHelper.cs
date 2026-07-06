using Unity.InferenceEngine;

/// <summary>
/// Category vector utilities for the Categories decoder.
/// One-hot order (see OneHot below): Walk=[0,0,0,1], Jump=[0,0,1,0],
/// Turn=[0,1,0,0], LookOverShoulder=[1,0,0,0].
/// </summary>
public enum MotionType
{
    Walk = 0,
    Jump = 1,
    Turn = 2,
    LookOverShoulder = 3
}

public static class CategoryHelper
{
    private static readonly float[][] OneHot = new float[][]
    {
        new float[] { 0f, 0f, 0f, 1f }, // Walk
        new float[] { 0f, 0f, 1f, 0f }, // Jump
        new float[] { 0f, 1f, 0f, 0f }, // Turn
        new float[] { 1f, 0f, 0f, 0f }, // LookOverShoulder
    };

    // (1, 4) one-hot category tensor for a single motion type. Caller must dispose.
    public static Tensor<float> GetCategoryTensor(MotionType type)
    {
        return new Tensor<float>(new TensorShape(1, 4),
            (float[])OneHot[(int)type].Clone());
    }

    /// <summary>
    /// Blended category tensor from weighted combination of types.
    /// e.g., 60% Walk + 40% Jump -> [0, 0, 0.4, 0.6].
    /// Weights are normalized. Caller must dispose.
    /// </summary>
    public static Tensor<float> BlendCategories(MotionType[] types, float[] weights)
    {
        float wSum = 0f;
        for (int i = 0; i < weights.Length; i++) wSum += weights[i];

        float[] result = new float[4];
        for (int i = 0; i < types.Length; i++)
        {
            float w = weights[i] / wSum;
            float[] oh = OneHot[(int)types[i]];
            for (int j = 0; j < 4; j++)
                result[j] += w * oh[j];
        }

        return new Tensor<float>(new TensorShape(1, 4), result);
    }
}
