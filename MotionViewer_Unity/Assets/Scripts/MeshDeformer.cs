using UnityEngine;
using Unity.InferenceEngine;
using System.Collections.Generic;
using System.IO;

/// <summary>
/// Applies decoded vertex frames to the Paladin mesh through the decoderIndex
/// mapping, wiring the VertexMapper output to the DecoderInference output.
///
/// Attach it to the Paladin GameObject (same one as VertexMapper), assign meshFilter
/// and decoderIndexAsset, then call SetFrames() and ApplyFrame() each frame.
/// </summary>
public class MeshDeformer : MonoBehaviour
{
    private const int DECODER_VERT_COUNT = 7825;

    [Header("Mesh")]
    [Tooltip("The MeshFilter holding the Paladin mesh.")]
    public MeshFilter meshFilter;

    [Header("Mapping Data")]
    [Tooltip("decoderIndex.bytes produced by VertexMapper.")]
    public TextAsset decoderIndexAsset;

    // Decoded frames: [T][7825] vertices already in Unity coords.
    private Vector3[][] _allFrames;

    // Unity vertex index -> decoder vertex index.
    private int[] _decoderIndex;

    // Preallocated once and reused every frame to avoid GC churn in SetVertices.
    private Vector3[] _vertexBuffer;
    private List<Vector3> _normalList;

    // Normals are accumulated per decoder vertex, then averaged, so UV-split
    // duplicates share one smooth normal instead of showing a seam.
    private Vector3[] _decoderNormals;
    private int[] _decoderNormalCount;

    private Mesh _mesh;

    /// <summary>True after mesh + decoderIndex are initialized.</summary>
    public bool IsReady => _decoderIndex != null;

    /// <summary>
    /// Explicit initialization - safe to call multiple times (idempotent).
    /// Call from other scripts to ensure MeshDeformer is ready before Start() order matters.
    /// </summary>
    public void Initialize()
    {
        if (IsReady) return;
        if (meshFilter == null)
        {
            Debug.LogError("[MeshDeformer] No MeshFilter assigned.");
            return;
        }

        _mesh = meshFilter.mesh;
        _mesh.MarkDynamic();
        _vertexBuffer = new Vector3[_mesh.vertexCount];
        _normalList = new List<Vector3>(_mesh.vertexCount);
        _decoderNormals = new Vector3[DECODER_VERT_COUNT];
        _decoderNormalCount = new int[DECODER_VERT_COUNT];
        LoadDecoderIndex();
    }

    void Start()
    {
        Initialize();
    }

    private void LoadDecoderIndex()
    {
        if (decoderIndexAsset == null)
        {
            Debug.LogError("[MeshDeformer] No decoderIndex asset assigned.");
            return;
        }

        byte[] raw = decoderIndexAsset.bytes;
        int count = System.BitConverter.ToInt32(raw, 0);
        _decoderIndex = new int[count];
        System.Buffer.BlockCopy(raw, 4, _decoderIndex, 0, count * 4);

        Debug.Log($"[MeshDeformer] Loaded decoderIndex: {count} entries");

        // Validate mapping quality
        var uniqueSet = new System.Collections.Generic.HashSet<int>();
        int outOfRange = 0;
        for (int i = 0; i < count; i++)
        {
            uniqueSet.Add(_decoderIndex[i]);
            if (_decoderIndex[i] < 0 || _decoderIndex[i] >= DECODER_VERT_COUNT)
                outOfRange++;
        }
        Debug.Log($"[MeshDeformer] decoderIndex coverage: {uniqueSet.Count}/{DECODER_VERT_COUNT} " +
                  $"unique decoder verts, {outOfRange} out-of-range");
        if (uniqueSet.Count < DECODER_VERT_COUNT / 2)
        {
            Debug.LogError($"[MeshDeformer] decoderIndex is CORRUPT - only {uniqueSet.Count}/{DECODER_VERT_COUNT} " +
                           "unique decoder verts. Regenerate with VertexMapper.");
        }

        if (count != _mesh.vertexCount)
        {
            Debug.LogWarning($"[MeshDeformer] decoderIndex length ({count}) != " +
                             $"mesh vertex count ({_mesh.vertexCount})");
        }
    }

    /// <summary>
    /// Sets the decoded frames from DecoderInference output.
    /// </summary>
    public void SetFrames(Vector3[][] frames)
    {
        _allFrames = frames;
        Debug.Log($"[MeshDeformer] Loaded {frames.Length} frames, " +
                  $"{frames[0].Length} verts/frame");
    }

    /// <summary>
    /// Applies a single frame to the mesh.
    /// </summary>
    public void ApplyFrame(int frameIndex)
    {
        if (_allFrames == null || _decoderIndex == null) return;
        if (frameIndex < 0 || frameIndex >= _allFrames.Length) return;

        Vector3[] decoderVerts = _allFrames[frameIndex];

        for (int i = 0; i < _vertexBuffer.Length; i++)
            _vertexBuffer[i] = decoderVerts[_decoderIndex[i]];

        _mesh.SetVertices(_vertexBuffer);
        _mesh.RecalculateNormals();
        SmoothSeamNormals();
        _mesh.RecalculateTangents();
        _mesh.RecalculateBounds();
    }

    /// <summary>
    /// Averages normals across Unity vertices that share the same decoder vertex.
    /// Fixes hard-edge artifacts at UV seams (e.g., shoulders, helmet edges).
    /// </summary>
    private void SmoothSeamNormals()
    {
        // Read normals into a reusable list. Unlike the allocating _mesh.normals
        // getter (a fresh Vector3[] every call), GetNormals reuses the list's
        // internal buffer, so this no longer creates per-frame GC garbage.
        _mesh.GetNormals(_normalList);
        int count = _normalList.Count;

        // Accumulate normals per decoder vertex
        System.Array.Clear(_decoderNormals, 0, DECODER_VERT_COUNT);
        System.Array.Clear(_decoderNormalCount, 0, DECODER_VERT_COUNT);

        for (int i = 0; i < count; i++)
        {
            int di = _decoderIndex[i];
            _decoderNormals[di] += _normalList[i];
            _decoderNormalCount[di]++;
        }

        // Normalize averaged normals
        for (int d = 0; d < DECODER_VERT_COUNT; d++)
        {
            if (_decoderNormalCount[d] > 1)
                _decoderNormals[d] = _decoderNormals[d].normalized;
        }

        // Write back: all Unity verts sharing a decoder vert get the same smooth normal
        for (int i = 0; i < count; i++)
        {
            int di = _decoderIndex[i];
            if (_decoderNormalCount[di] > 1)
                _normalList[i] = _decoderNormals[di];
        }

        _mesh.SetNormals(_normalList);
    }

    /// <summary>Total number of loaded frames.</summary>
    public int FrameCount => _allFrames != null ? _allFrames.Length : 0;
}
