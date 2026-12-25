using UnityEngine;
using Unity.InferenceEngine;
using System.Diagnostics;
using System.Collections.Generic;
using Debug = UnityEngine.Debug;

/// <summary>
/// Shared, read-only asset bundle for decoder inference. One instance is owned by
/// <see cref="MultiCharacterController"/> and passed to every <see cref="CharacterInstance"/>
/// so all characters reuse the same ONNX models and latent vectors.
///
/// Rest-pose assets are intentionally omitted: they are not used by the synthesis
/// path (the rest pose is baked into the decoder / PCA basis).
/// </summary>
[System.Serializable]
public class DecoderAssets
{
    [Header("Decoder Models (ONNX)")]
    public ModelAsset decoderWalk;
    public ModelAsset decoderJump;
    public ModelAsset decoderTurn;
    public ModelAsset decoderLookOverShoulder;
    public ModelAsset decoderCategories;

    [Header("Latent Vectors - Base Decoders (expanded .bytes)")]
    public TextAsset latentWalk;
    public TextAsset latentJump;
    public TextAsset latentTurn;
    public TextAsset latentLookOverShoulder;

    [Header("Latent Vectors - Categories Decoder (expanded .bytes)")]
    public TextAsset catLatentWalk;
    public TextAsset catLatentJump;
    public TextAsset catLatentTurn;
    public TextAsset catLatentLookOverShoulder;

    // Base decoder models / latents indexed by motion (0=Walk..3=LOS).
    public ModelAsset[] BaseModels =>
        new[] { decoderWalk, decoderJump, decoderTurn, decoderLookOverShoulder };

    public TextAsset[] BaseLatents =>
        new[] { latentWalk, latentJump, latentTurn, latentLookOverShoulder };

    // Categories-decoder latents, same 0=Walk..3=LOS order.
    public TextAsset[] CatLatents =>
        new[] { catLatentWalk, catLatentJump, catLatentTurn, catLatentLookOverShoulder };
}

/// <summary>
/// Per-character state plus a synthesis/playback wrapper for the multi-character viewer.
///
/// Wraps exactly one <see cref="MeshDeformer"/> and one <see cref="AnimationPlayer"/>
/// (both living on a spawned character GameObject), holds the character's own decoder
/// selection and blend weights, and runs synthesis through a SHARED
/// <see cref="DecoderInference"/> worker.
///
/// The synthesis logic is a faithful extraction of the original
/// MotionControlUI.OnSynthesize / SynthesizeWith* / BuildBlendedLatent methods, with
/// UI side effects replaced by the <see cref="LastStatus"/> string and with the
/// decoder model restored on every early-return path (resource-safe).
/// </summary>
public class CharacterInstance
{
    // 4 base motions and their 0..3 order are baked into the exported decoders
    // and latents, so changing this constant alone is not enough - the ONNX models
    // and .bytes must be re-exported to match, otherwise indexing breaks silently.
    public const int MOTION_COUNT = 4;

    /// <summary>Decoder-selection index that means "use the Categories decoder".</summary>
    public const int CATEGORIES_DECODER = 4;

    private static readonly string[] MotionNames =
        { "Walk", "Jump", "Turn", "LookOverShoulder" };

    //  Identity / components
    public int Id { get; }
    public GameObject GameObject { get; }
    public Transform Transform => GameObject != null ? GameObject.transform : null;
    public MeshDeformer Deformer { get; }
    public AnimationPlayer Player { get; }

    //  Per-character control state
    /// <summary>0=Walk, 1=Jump, 2=Turn, 3=LookOverShoulder, 4=Categories.</summary>
    public int SelectedDecoder = CATEGORIES_DECODER;

    /// <summary>Raw (un-normalized) blend weights per motion; normalized at synth time.</summary>
    public readonly float[] Weights = { 1f, 0f, 0f, 0f };

    /// <summary>Human-readable status of the last synthesis attempt.</summary>
    public string LastStatus { get; private set; } = "Ready";

    public CharacterInstance(int id, GameObject go, MeshDeformer deformer, AnimationPlayer player)
    {
        Id = id;
        GameObject = go;
        Deformer = deformer;
        Player = player;
    }

    //  Playback passthrough
    public bool IsPlaying => Player != null && Player.IsPlaying;
    public int CurrentFrame => Player != null ? Player.CurrentFrame : 0;
    public int TotalFrames => Player != null ? Player.TotalFrames : 0;
    public bool HasFrames => TotalFrames > 0;

    public float Fps
    {
        get => Player != null ? Player.fps : 0f;
        set { if (Player != null) Player.fps = value; }
    }

    public void Play() { if (Player != null) Player.Play(); }
    public void Pause() { if (Player != null) Player.Pause(); }
    public void Stop() { if (Player != null) Player.Stop(); }
    public void SetFrame(int frame) { if (Player != null) Player.SetFrame(frame); }

    /// <summary>
    /// Copies this character's decoder selection and blend weights into another character
    /// (used by the UI "Apply to All" shortcut). Does not synthesize.
    /// </summary>
    public void CopySettingsTo(CharacterInstance other)
    {
        if (other == null || other == this) return;
        other.SelectedDecoder = SelectedDecoder;
        for (int i = 0; i < MOTION_COUNT; i++)
            other.Weights[i] = Weights[i];
    }

    /// <summary>
    /// Synthesizes this character's animation from its current decoder + weights using the
    /// shared inference worker, then loads the frames into its AnimationPlayer and plays.
    /// Returns true on success; on failure returns false and sets <see cref="LastStatus"/>.
    /// </summary>
    public bool Synthesize(DecoderInference shared, DecoderAssets assets)
    {
        if (shared == null || Player == null)
        {
            LastStatus = "Synthesis unavailable (missing inference or player)";
            return false;
        }

        var sw = Stopwatch.StartNew();

        // Collect & normalize this character's weights.
        float sum = 0f;
        int activeCount = 0;
        for (int i = 0; i < MOTION_COUNT; i++)
        {
            sum += Weights[i];
            if (Weights[i] > 0.001f) activeCount++;
        }

        if (sum < 0.001f)
        {
            LastStatus = "Set at least one weight > 0";
            return false;
        }

        float[] weights = new float[MOTION_COUNT];
        for (int i = 0; i < MOTION_COUNT; i++)
            weights[i] = Weights[i] / sum;

        Debug.Log($"[CharacterInstance {Id}] Synthesize: decoder={DecoderName(SelectedDecoder)}, " +
                  $"weights=[{weights[0]:F2}, {weights[1]:F2}, {weights[2]:F2}, {weights[3]:F2}]");

        LastStatus = "Synthesis failed (see the log)"; // unless a helper gives a better reason
        Vector3[][] frames =
            (SelectedDecoder == CATEGORIES_DECODER)
                ? SynthesizeWithCategories(shared, assets, weights, activeCount)
                : SynthesizeWithBaseDecoder(shared, assets, weights, activeCount, SelectedDecoder);

        if (frames == null)
            return false;

        sw.Stop();
        long inferMs = sw.ElapsedMilliseconds;

        Player.SetFrames(frames);
        Player.Play();

        LastStatus = $"Synthesized {frames.Length} frames | {inferMs}ms";
        Debug.Log($"[CharacterInstance {Id}] Synthesis complete: {frames.Length} frames, {inferMs}ms");
        return true;
    }

    /// <summary>
    /// Blends latent vectors via SLERP, runs through the selected base decoder.
    /// </summary>
    private Vector3[][] SynthesizeWithBaseDecoder(DecoderInference shared, DecoderAssets assets,
        float[] weights, int activeCount, int decoderIdx)
    {
        ModelAsset[] baseModels = assets.BaseModels;
        TextAsset[] baseLatents = assets.BaseLatents;

        if (baseModels[decoderIdx] == null)
        {
            Debug.LogWarning($"[CharacterInstance {Id}] decoder{MotionName(decoderIdx)} not assigned!");
            LastStatus = $"Decoder not assigned for {MotionName(decoderIdx)}";
            return null;
        }

        shared.LoadModel(baseModels[decoderIdx]);
        var latent = BuildBlendedLatent(baseLatents, weights, activeCount);
        if (latent == null)
        {
            shared.RestoreOriginalModel();
            return null;
        }

        var frames = shared.RunInference(latent);
        latent.Dispose();
        shared.RestoreOriginalModel();
        return frames;
    }

    /// <summary>
    /// Blends latent vectors via SLERP, builds the blended category vector,
    /// runs through the Categories decoder.
    /// </summary>
    private Vector3[][] SynthesizeWithCategories(DecoderInference shared, DecoderAssets assets,
        float[] weights, int activeCount)
    {
        if (assets.decoderCategories == null)
        {
            Debug.LogWarning($"[CharacterInstance {Id}] Categories decoder not assigned!");
            LastStatus = "Categories decoder not assigned";
            return null;
        }

        shared.LoadModel(assets.decoderCategories);

        // Build blended category vector from the active motions.
        var activeTypes = new List<MotionType>();
        var activeWeights = new List<float>();
        for (int i = 0; i < MOTION_COUNT; i++)
        {
            if (weights[i] > 0.001f)
            {
                activeTypes.Add((MotionType)i);
                activeWeights.Add(weights[i]);
            }
        }

        var categoryTensor = CategoryHelper.BlendCategories(
            activeTypes.ToArray(), activeWeights.ToArray());

        var latent = BuildBlendedLatent(assets.CatLatents, weights, activeCount);
        if (latent == null)
        {
            Debug.LogWarning($"[CharacterInstance {Id}] Categories: latent build failed (missing catLatent asset?)");
            categoryTensor.Dispose();
            shared.RestoreOriginalModel();
            return null;
        }

        var frames = shared.RunCategoriesInference(latent, categoryTensor);

        latent.Dispose();
        categoryTensor.Dispose();
        shared.RestoreOriginalModel();
        return frames;
    }

    /// <summary>
    /// Loads, resizes, and SLERP-blends latent vectors based on weights.
    /// Returns a single blended tensor (1, maxT, 80). Caller must dispose.
    /// </summary>
    private Tensor<float> BuildBlendedLatent(TextAsset[] assets, float[] weights, int activeCount)
    {
        if (activeCount == 1)
        {
            for (int i = 0; i < MOTION_COUNT; i++)
            {
                if (weights[i] > 0.5f)
                {
                    if (assets[i] == null)
                    {
                        Debug.LogWarning($"[CharacterInstance {Id}] Latent not assigned for {MotionName(i)}!");
                        LastStatus = $"Latent not assigned for {MotionName(i)}";
                        return null;
                    }
                    return LatentVectorLoader.LoadFromBytes(assets[i]);
                }
            }
        }

        var tensors = new List<Tensor<float>>();
        var activeW = new List<float>();
        int maxT = 0;

        for (int i = 0; i < MOTION_COUNT; i++)
        {
            if (weights[i] > 0.001f)
            {
                if (assets[i] == null)
                {
                    Debug.LogWarning($"[CharacterInstance {Id}] Latent not assigned for {MotionName(i)}!");
                    LastStatus = $"Latent not assigned for {MotionName(i)}";
                    foreach (var t in tensors) t.Dispose();
                    return null;
                }
                var tensor = LatentVectorLoader.LoadFromBytes(assets[i]);
                tensors.Add(tensor);
                activeW.Add(weights[i]);
                if (tensor.shape[1] > maxT) maxT = tensor.shape[1];
            }
        }

        // Length-match all to maxT by looping each clip's native cycle.
        var resized = new List<Tensor<float>>();
        for (int i = 0; i < tensors.Count; i++)
            resized.Add(MotionBlender.MatchLength(tensors[i], maxT));

        // Iterative pairwise SLERP blending
        Tensor<float> result = resized[0];
        float cumW = activeW[0];

        for (int i = 1; i < resized.Count; i++)
        {
            float t = activeW[i] / (cumW + activeW[i]);
            var blended = MotionBlender.BlendExpanded(result, resized[i], t);

            if (result != resized[0] || i > 1) result.Dispose();
            result = blended;
            cumW += activeW[i];
        }

        // Dispose intermediates
        for (int i = 0; i < tensors.Count; i++)
        {
            tensors[i].Dispose();
            if (resized[i] != tensors[i] && resized[i] != result)
                resized[i].Dispose();
        }

        return result;
    }

    private static string MotionName(int i) =>
        (i >= 0 && i < MotionNames.Length) ? MotionNames[i] : $"#{i}";

    private static string DecoderName(int i) =>
        (i == CATEGORIES_DECODER) ? "Categories" : MotionName(i);
}
