using UnityEngine;
using Unity.InferenceEngine;
using System.Diagnostics;
using System.Linq;
using Debug = UnityEngine.Debug;

/// <summary>
/// Runs ONNX decoder inference via Sentis. Supports both base decoders
/// (single latent input) and the Categories decoder (latent + category inputs).
///
/// Attach it to a GameObject, assign the decoder ONNX model in the Inspector, then
/// call RunInference() or RunCategoriesInference() from another script.
/// </summary>
public class DecoderInference : MonoBehaviour
{
    private const int DECODER_VERT_COUNT = 7825;
    private const int OUTPUT_DIM = 23475; // 7825 * 3

    [Header("ONNX Model")]
    [Tooltip("Drag a decoder .onnx file here.")]
    public ModelAsset modelAsset;

    private Model _model;
    private Worker _worker;

    /// <summary>True after model and worker are initialized.</summary>
    public bool IsReady { get; private set; }

    void Start()
    {
        Initialize();
    }

    public void Initialize()
    {
        if (IsReady) return;
        if (modelAsset == null)
        {
            Debug.LogError("[DecoderInference] No ModelAsset assigned.");
            return;
        }

        _model = ModelLoader.Load(modelAsset);
        // the backend is pinned to GPUCompute because the decoders were only
        // validated there; there is no CPU fallback, so a machine without a compute
        // GPU fails here instead of silently running much slower.
        _worker = new Worker(_model, BackendType.GPUCompute);
        IsReady = true;

        Debug.Log($"[DecoderInference] Model loaded. Inputs: {_model.inputs.Count}, " +
                  $"Outputs: {_model.outputs.Count}");
    }

    /// <summary>
    /// Loads a different ONNX model at runtime (e.g., switching between decoders).
    /// Does NOT modify the serialized modelAsset field.
    /// </summary>
    public void LoadModel(ModelAsset newModelAsset)
    {
        _worker?.Dispose();
        _model = ModelLoader.Load(newModelAsset);
        _worker = new Worker(_model, BackendType.GPUCompute);
        IsReady = true;
        Debug.Log("[DecoderInference] Model reloaded.");
    }

    /// <summary>
    /// Reloads the original serialized modelAsset (restores after a LoadModel swap).
    /// </summary>
    public void RestoreOriginalModel()
    {
        if (modelAsset == null) return;
        _worker?.Dispose();
        _model = ModelLoader.Load(modelAsset);
        _worker = new Worker(_model, BackendType.GPUCompute);
        IsReady = true;
        Debug.Log("[DecoderInference] Original model restored.");
    }

    private bool HasInput(string name)
    {
        return _model != null && _model.inputs.Any(i => i.name == name);
    }

    /// <summary>
    /// Runs inference with a single latent input (base decoders: Walk, Jump, Turn, LookOverShoulder).
    /// Input: latent tensor shape (1, T, 80).
    /// Returns: Vector3[T][7825] with coordinate transform applied (negate X).
    /// </summary>
    public Vector3[][] RunInference(Tensor<float> latentInput)
    {
        var sw = Stopwatch.StartNew();

        _worker.SetInput("latent_input", latentInput);
        _worker.Schedule();

        var outputGPU = _worker.PeekOutput("mesh_vertices") as Tensor<float>;
        var output = outputGPU.ReadbackAndClone();

        sw.Stop();

        int T = output.shape[1];
        int outputDim = output.shape[2];

        Debug.Log($"[DecoderInference] Inference done: shape=({output.shape[0]}, {T}, {outputDim}), " +
                  $"time={sw.ElapsedMilliseconds}ms");

        var frames = ParseOutput(output, T);
        output.Dispose();
        return frames;
    }

    /// <summary>
    /// Runs inference with the Categories decoder (latent + category inputs).
    /// latent shape: (1, T, 80), category shape: (1, 4).
    /// Returns: Vector3[T][7825] with coordinate transform applied.
    /// </summary>
    public Vector3[][] RunCategoriesInference(Tensor<float> latentInput, Tensor<float> categoryInput)
    {
        var sw = Stopwatch.StartNew();

        _worker.SetInput("latent_input", latentInput);
        _worker.SetInput("category_input", categoryInput);
        _worker.Schedule();

        var outputGPU = _worker.PeekOutput("mesh_vertices") as Tensor<float>;
        var output = outputGPU.ReadbackAndClone();

        sw.Stop();

        int T = output.shape[1];
        Debug.Log($"[DecoderInference] Categories inference done: shape=({output.shape[0]}, {T}, {output.shape[2]}), " +
                  $"time={sw.ElapsedMilliseconds}ms");

        var frames = ParseOutput(output, T);
        output.Dispose();
        return frames;
    }

    /// <summary>
    /// Parses output tensor (1, T, 23475) into Vector3[T][7825].
    /// Applies coordinate transform: negate X (Unity vs training convention).
    /// </summary>
    private Vector3[][] ParseOutput(Tensor<float> output, int T)
    {
        var frames = new Vector3[T][];
        bool hasNaN = false;

        for (int t = 0; t < T; t++)
        {
            frames[t] = new Vector3[DECODER_VERT_COUNT];
            for (int v = 0; v < DECODER_VERT_COUNT; v++)
            {
                float x = output[0, t, v * 3];
                float y = output[0, t, v * 3 + 1];
                float z = output[0, t, v * 3 + 2];

                if (float.IsNaN(x) || float.IsNaN(y) || float.IsNaN(z) ||
                    float.IsInfinity(x) || float.IsInfinity(y) || float.IsInfinity(z))
                {
                    hasNaN = true;
                }

                // Coordinate transform: negate X (Blender OBJ -> Unity)
                frames[t][v] = new Vector3(-x, y, z);
            }
        }

        if (hasNaN)
            Debug.LogWarning("[DecoderInference] WARNING: Output contains NaN or Inf values!");

        return frames;
    }

    void OnDestroy()
    {
        _worker?.Dispose();
    }
}
