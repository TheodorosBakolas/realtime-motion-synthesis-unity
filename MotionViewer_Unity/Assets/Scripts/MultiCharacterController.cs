using UnityEngine;
using System.Collections.Generic;

/// <summary>
/// Spawns and owns up to N Paladin characters at runtime (crowd demo), lays them out in
/// a row, optionally reframes the camera, and routes UI commands to either the active
/// character or to all characters at once.
///
/// Design:
///  - All characters share ONE <see cref="DecoderInference"/> worker (sequential synthesis).
///  - Characters are spawned from a clean template derived from the original Paladin
///    (mesh + material + decoderIndex mapping), so the scene file stays clean.
///  - The original Paladin GameObject is disabled at runtime; the spawned crowd replaces it.
///    The shared Sentis Worker is pre-initialized BEFORE the Paladin is disabled and lives
///    independently of that GameObject's active state (it is only disposed in
///    DecoderInference.OnDestroy), so synthesis keeps working after the Paladin is hidden.
///
/// Build is driven by <see cref="MotionControlUI"/>, which already owns the decoder/latent
/// assets and the shared inference reference, by calling <see cref="Build"/> once at startup.
/// </summary>
public class MultiCharacterController : MonoBehaviour
{
    // capped at 3 because synthesis is sequential on one shared worker, so more
    // characters would only grow the per-"Synthesize ALL" latency instead of running
    // in parallel; this is a demo crowd, not a scalability target.
    public const int MAX_CHARACTERS = 3;

    [Header("Crowd")]
    [Tooltip("How many characters to show (clamped to 1..3).")]
    [Range(1, MAX_CHARACTERS)]
    public int characterCount = 3;

    [Tooltip("Give each character a different default motion so 'Synthesize ALL' shows a varied " +
             "crowd out of the box (char 0=Walk, 1=Jump, 2=Turn). Uncheck for a uniform crowd.")]
    public bool diversifyDefaultMotions = true;

    [Header("Layout")]
    [Tooltip("World-space spacing between characters along X. 0 = auto from mesh bounds.")]
    public float spacing = 0f;
    [Tooltip("Multiplier applied to the auto-computed mesh width when spacing == 0.")]
    public float spacingFactor = 1.4f;

    [Header("Camera Framing (opt-in)")]
    [Tooltip("If true, move the camera back along Z so all characters fit in view.")]
    public bool reframeCamera = false;
    [Tooltip("Camera to reframe. Falls back to Camera.main when null.")]
    public Camera targetCamera;
    [Tooltip("Extra horizontal world-space margin added when reframing.")]
    public float cameraMargin = 40f;

    //  Runtime state
    private readonly List<CharacterInstance> _characters = new List<CharacterInstance>();
    private DecoderInference _inference;
    private DecoderAssets _assets;
    private int _activeIndex = 0;
    private float _rowWidth = 0f;
    private bool _built = false;

    //  Public accessors
    public bool IsBuilt => _built;
    public int Count => _characters.Count;
    public int ActiveIndex => _activeIndex;
    public IReadOnlyList<CharacterInstance> Characters => _characters;
    public DecoderInference SharedInference => _inference;
    public DecoderAssets Assets => _assets;

    public CharacterInstance Active =>
        (_activeIndex >= 0 && _activeIndex < _characters.Count) ? _characters[_activeIndex] : null;

    public CharacterInstance Get(int i) =>
        (i >= 0 && i < _characters.Count) ? _characters[i] : null;

    /// <summary>
    /// Builds the crowd: derives the character template from the shared inference's GameObject
    /// (the original Paladin), spawns <see cref="characterCount"/> characters, lays them out,
    /// disables the original Paladin, and optionally reframes the camera. Idempotent.
    /// </summary>
    public bool Build(DecoderInference inference, DecoderAssets assets)
    {
        if (_built) return true;

        if (inference == null || assets == null)
        {
            Debug.LogError("[MultiCharacterController] Build failed: inference or assets is null.");
            return false;
        }

        _inference = inference;
        _assets = assets;
        characterCount = Mathf.Clamp(characterCount, 1, MAX_CHARACTERS);

        // The shared inference lives on the original Paladin GameObject.
        GameObject paladin = inference.gameObject;

        // Pre-initialize the worker BEFORE disabling the Paladin so it is valid afterwards.
        inference.Initialize();

        // Derive the spawn template from the Paladin's components.
        var srcFilter = paladin.GetComponent<MeshFilter>();
        var srcRenderer = paladin.GetComponent<MeshRenderer>();
        var srcDeformer = paladin.GetComponent<MeshDeformer>();

        if (srcFilter == null || srcRenderer == null || srcDeformer == null)
        {
            Debug.LogError("[MultiCharacterController] Build failed: Paladin is missing " +
                           "MeshFilter / MeshRenderer / MeshDeformer.");
            return false;
        }

        Mesh templateMesh = srcFilter.sharedMesh;
        Material templateMaterial = srcRenderer.sharedMaterial;
        TextAsset decoderIndexAsset = srcDeformer.decoderIndexAsset;

        if (templateMesh == null || templateMaterial == null || decoderIndexAsset == null)
        {
            Debug.LogError("[MultiCharacterController] Build failed: template mesh/material/" +
                           "decoderIndex could not be derived from the Paladin.");
            return false;
        }

        // Hide the original Paladin (its Worker keeps working - see class summary).
        paladin.SetActive(false);

        // Spawn a clean crowd.
        for (int i = 0; i < characterCount; i++)
        {
            var c = SpawnCharacter(i, templateMesh, templateMaterial, decoderIndexAsset);
            if (diversifyDefaultMotions)
                ApplyDefaultMotion(c, i % CharacterInstance.MOTION_COUNT);
            _characters.Add(c);
        }

        LayoutCharacters(templateMesh);
        if (reframeCamera) ReframeCamera();

        _activeIndex = 0;
        _built = true;
        Debug.Log($"[MultiCharacterController] Built crowd of {_characters.Count} character(s).");
        return true;
    }

    private CharacterInstance SpawnCharacter(int id, Mesh mesh, Material material, TextAsset decoderIndexAsset)
    {
        var go = new GameObject($"Character_{id}");
        go.transform.SetParent(transform, false);

        var mf = go.AddComponent<MeshFilter>();
        mf.sharedMesh = mesh; // MeshDeformer.Initialize() will instance a per-object copy via .mesh

        var mr = go.AddComponent<MeshRenderer>();
        mr.sharedMaterial = material;

        var deformer = go.AddComponent<MeshDeformer>();
        deformer.meshFilter = mf;
        deformer.decoderIndexAsset = decoderIndexAsset;
        deformer.Initialize();

        var player = go.AddComponent<AnimationPlayer>();
        player.meshDeformer = deformer;
        player.fps = 30f;
        player.loop = true;

        return new CharacterInstance(id, go, deformer, player);
    }

    /// <summary>
    /// Sets a one-hot blend weight for <paramref name="motionIndex"/> (0=Walk, 1=Jump, 2=Turn,
    /// 3=LookOverShoulder) on the Categories decoder, so the character defaults to a single,
    /// distinct motion. Used to diversify the crowd at spawn time.
    /// </summary>
    private static void ApplyDefaultMotion(CharacterInstance c, int motionIndex)
    {
        if (c == null) return;
        motionIndex = Mathf.Clamp(motionIndex, 0, CharacterInstance.MOTION_COUNT - 1);
        c.SelectedDecoder = CharacterInstance.CATEGORIES_DECODER;
        for (int m = 0; m < CharacterInstance.MOTION_COUNT; m++)
            c.Weights[m] = (m == motionIndex) ? 1f : 0f;
    }

    private void LayoutCharacters(Mesh templateMesh)
    {
        int n = _characters.Count;
        if (n == 0) return;

        float step = spacing;
        if (step <= 0f)
        {
            float width = (templateMesh != null) ? templateMesh.bounds.size.x : 1f;
            step = Mathf.Max(width * spacingFactor, 0.001f);
        }

        for (int i = 0; i < n; i++)
        {
            float x = (i - (n - 1) * 0.5f) * step;
            var tr = _characters[i].Transform;
            if (tr != null) tr.position = new Vector3(x, 0f, 0f);
        }

        _rowWidth = (n - 1) * step;
    }

    private void ReframeCamera()
    {
        Camera cam = targetCamera != null ? targetCamera : Camera.main;
        if (cam == null) return;

        // Horizontal half-FOV derived from the vertical FOV and the current aspect ratio.
        float vFovRad = cam.fieldOfView * Mathf.Deg2Rad;
        float hHalf = Mathf.Atan(Mathf.Tan(vFovRad * 0.5f) * Mathf.Max(cam.aspect, 0.0001f));
        float halfWidth = _rowWidth * 0.5f + cameraMargin;
        float dist = halfWidth / Mathf.Max(Mathf.Tan(hHalf), 0.0001f);

        Vector3 pos = cam.transform.position;
        // Center horizontally on the row, keep height, move back along -Z to fit the row width.
        cam.transform.position = new Vector3(0f, pos.y, -Mathf.Abs(dist));
    }

    //
    // Active-character selection
    //

    public void SetActive(int i)
    {
        if (_characters.Count == 0) return;
        _activeIndex = Mathf.Clamp(i, 0, _characters.Count - 1);
    }

    public void NextActive()
    {
        if (_characters.Count == 0) return;
        _activeIndex = (_activeIndex + 1) % _characters.Count;
    }

    public void PrevActive()
    {
        if (_characters.Count == 0) return;
        _activeIndex = (_activeIndex - 1 + _characters.Count) % _characters.Count;
    }

    //
    // Command routing (active character + crowd-wide)
    //

    /// <summary>Synthesizes only the active character. Returns true on success.</summary>
    public bool SynthesizeActive()
    {
        if (Active == null) return false;
        bool ok = Active.Synthesize(_inference, _assets);
        ReclaimSynthesisGarbage();
        return ok;
    }

    /// <summary>
    /// Synthesizes every character using its own decoder + weights.
    /// Returns how many succeeded.
    /// </summary>
    public int SynthesizeAll()
    {
        int done = 0;
        foreach (var c in _characters)
            if (c.Synthesize(_inference, _assets)) done++;
        ReclaimSynthesisGarbage();
        return done;
    }

    /// <summary>
    /// Forces a blocking garbage collection immediately after synthesis.
    ///
    /// Synthesis replaces each character's decoded frames - a large
    /// Vector3[T][7825] array (~tens of MB for the whole crowd) - so the previous
    /// frames (plus inference tensors) become garbage all at once. Left alone, the
    /// runtime would collect that later at an uncontrolled time, often landing mid-
    /// playback and showing up as a hitch at the loop point. Collecting here moves
    /// that cost into the synthesis pause, which the user already perceives as a
    /// short delay, keeping playback smooth afterwards.
    /// </summary>
    private static void ReclaimSynthesisGarbage()
    {
        System.GC.Collect();
    }

    public void PlayAll() { foreach (var c in _characters) c.Play(); }
    public void PauseAll() { foreach (var c in _characters) c.Pause(); }
    public void StopAll() { foreach (var c in _characters) c.Stop(); }

    public void SetFpsAll(float fps) { foreach (var c in _characters) c.Fps = fps; }

    /// <summary>Copies the active character's decoder + weights to all other characters.</summary>
    public void ApplyActiveSettingsToAll()
    {
        var a = Active;
        if (a == null) return;
        foreach (var c in _characters)
            if (c != a) a.CopySettingsTo(c);
    }
}
