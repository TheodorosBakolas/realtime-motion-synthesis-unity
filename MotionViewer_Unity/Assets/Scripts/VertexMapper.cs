using UnityEngine;
using System.IO;

/// <summary>
/// Builds a vertex mapping from Unity mesh vertices (with UV-split duplicates)
/// to decoder output indices (7825 unique vertices).
///
/// You assign the imported Paladin mesh and its reference data, then run either on
/// Play or by calling BuildMapping() from another script. It discovers the coordinate
/// transform Unity applied to the OBJ and, for each Unity vertex, finds the nearest
/// decoder vertex; the resulting int[] decoderIndex is written to
/// Assets/Mesh/decoderIndex.bytes.
///
/// The reference data (Paladin_obj_reference.bytes) contains the 7825 vertex
/// positions exactly as they appear in the OBJ file. By comparing these against
/// mesh.vertices (which Unity may have transformed), we recover the coordinate mapping.
/// </summary>
public class VertexMapper : MonoBehaviour
{
    [Header("Mesh")]
    [Tooltip("The MeshFilter holding the imported Paladin mesh.")]
    public MeshFilter meshFilter;

    [Tooltip("(Optional) Assign the imported Mesh asset directly to bypass MeshFilter. " +
             "Use this if MeshDeformer modifies the MeshFilter's mesh at runtime.")]
    public Mesh meshAsset;

    [Header("Reference Data")]
    [Tooltip("Paladin_obj_reference.bytes - 7825 x 3 float32 (OBJ vertex positions).")]
    public TextAsset objReferenceAsset;

    [Header("Output")]
    [Tooltip("If true, saves decoderIndex.bytes to Assets/Mesh/ when mapping is built.")]
    public bool saveToFile = true;

    // decoderIndex[unityVertexIndex] = decoderVertexIndex (0..7824).
    [HideInInspector]
    public int[] decoderIndex;

    // Coordinate transform discovered during mapping; apply it to decoder output to
    // convert npy -> Unity coords. Signs multiply each axis, swizzle reorders them.
    [HideInInspector]
    public Vector3 coordSigns;
    [HideInInspector]
    public int[] coordSwizzle; // e.g. [0,1,2] = XYZ, [0,2,1] = XZY

    // 7825 is the Paladin decoder's unique-vertex count, hardcoded here so the
    // reference buffer can be validated; a different character must update this value.
    private const int DECODER_VERT_COUNT = 7825;

    [Header("Settings")]
    [Tooltip("Enable to rebuild mapping on Play. Disable after first successful run.")]
    public bool autoRun = false;

    void Start()
    {
        if (autoRun)
            BuildMapping();
    }

    [ContextMenu("Build Mapping")]
    private void BuildMappingManual() => BuildMapping();

    public void BuildMapping()
    {
        if (meshFilter == null)
        {
            Debug.LogError("[VertexMapper] No MeshFilter assigned.");
            return;
        }
        if (objReferenceAsset == null)
        {
            Debug.LogError("[VertexMapper] No reference data assigned.");
            return;
        }

        // Use meshAsset directly if assigned (avoids reading deformed mesh from MeshFilter)
        Mesh mesh = meshAsset != null ? meshAsset : meshFilter.sharedMesh;
        if (mesh == null)
        {
            Debug.LogError("[VertexMapper] No mesh found. Assign meshAsset or ensure MeshFilter has a mesh.");
            return;
        }

        if (!mesh.isReadable)
        {
            Debug.LogError("[VertexMapper] Mesh is not readable. " +
                           "Select the OBJ in Project window -> Inspector -> Model tab -> " +
                           "enable 'Read/Write' checkbox -> click Apply.");
            return;
        }

        Vector3[] unityVerts = mesh.vertices;
        Debug.Log($"[VertexMapper] Unity mesh: {unityVerts.Length} vertices, " +
                  $"{mesh.triangles.Length / 3} triangles");

        // Parse reference .bytes: [ndim:i32][dims:i32xN][data:f32 row-major]
        Vector3[] refVerts = LoadBytesAsVec3(objReferenceAsset.bytes);
        if (refVerts == null) return;

        Debug.Log($"[VertexMapper] Reference: {refVerts.Length} vertices");
        if (refVerts.Length != DECODER_VERT_COUNT)
        {
            Debug.LogError($"[VertexMapper] Expected {DECODER_VERT_COUNT} reference vertices, " +
                           $"got {refVerts.Length}");
            return;
        }

        // Discover coordinate transform by testing permutations
        DetectCoordinateTransform(unityVerts, refVerts);

        // Apply discovered transform to reference vertices
        Vector3[] transformedRef = new Vector3[refVerts.Length];
        for (int i = 0; i < refVerts.Length; i++)
        {
            transformedRef[i] = ApplyTransform(refVerts[i]);
        }

        // Build mapping: for each Unity vertex, find nearest transformed reference vertex
        decoderIndex = new int[unityVerts.Length];
        float maxError = 0f;
        float totalError = 0f;
        bool[] covered = new bool[DECODER_VERT_COUNT];

        for (int u = 0; u < unityVerts.Length; u++)
        {
            float bestDist = float.MaxValue;
            int bestIdx = 0;
            for (int r = 0; r < transformedRef.Length; r++)
            {
                float dist = (unityVerts[u] - transformedRef[r]).sqrMagnitude;
                if (dist < bestDist)
                {
                    bestDist = dist;
                    bestIdx = r;
                }
            }
            decoderIndex[u] = bestIdx;
            float err = Mathf.Sqrt(bestDist);
            totalError += err;
            if (err > maxError) maxError = err;
            covered[bestIdx] = true;
        }

        int coveredCount = 0;
        for (int i = 0; i < DECODER_VERT_COUNT; i++)
            if (covered[i]) coveredCount++;

        Debug.Log($"[VertexMapper] Mapping built: {unityVerts.Length} Unity verts -> " +
                  $"{DECODER_VERT_COUNT} decoder verts");
        Debug.Log($"[VertexMapper] Coverage: {coveredCount}/{DECODER_VERT_COUNT} decoder verts used");
        Debug.Log($"[VertexMapper] Max error: {maxError:F6}, " +
                  $"Mean error: {totalError / unityVerts.Length:F6}");
        Debug.Log($"[VertexMapper] Coord transform: signs=({coordSigns.x}, {coordSigns.y}, " +
                  $"{coordSigns.z}), swizzle=[{coordSwizzle[0]},{coordSwizzle[1]},{coordSwizzle[2]}]");

        if (maxError > 0.01f)
        {
            Debug.LogWarning("[VertexMapper] Max error is high - coordinate transform " +
                             "may be incorrect. Check mesh import settings.");
        }

        if (saveToFile && coveredCount > DECODER_VERT_COUNT / 2)
        {
            SaveDecoderIndex();
        }
        else if (saveToFile)
        {
            Debug.LogWarning($"[VertexMapper] Coverage too low ({coveredCount}/{DECODER_VERT_COUNT}). " +
                             "Skipping save to avoid overwriting good data.");
        }
    }

    /// <summary>
    /// Tests all 6 axis permutations x 8 sign combinations (48 total)
    /// to find the transform that best maps reference -> Unity positions.
    /// Uses a sample of vertices for speed.
    /// </summary>
    private void DetectCoordinateTransform(Vector3[] unityVerts, Vector3[] refVerts)
    {
        // Sample Unity vertices evenly for fast comparison
        int sampleCount = Mathf.Min(200, unityVerts.Length);
        int step = Mathf.Max(1, unityVerts.Length / sampleCount);
        Vector3[] samples = new Vector3[sampleCount];
        for (int i = 0; i < sampleCount; i++)
            samples[i] = unityVerts[i * step];

        int[][] permutations = new int[][]
        {
            new[] {0, 1, 2}, new[] {0, 2, 1}, new[] {1, 0, 2},
            new[] {1, 2, 0}, new[] {2, 0, 1}, new[] {2, 1, 0}
        };
        float[] signOpts = { -1f, 1f };

        float bestTotalDist = float.MaxValue;
        coordSwizzle = new[] { 0, 1, 2 };
        coordSigns = Vector3.one;

        foreach (var perm in permutations)
        {
            foreach (float sx in signOpts)
                foreach (float sy in signOpts)
                    foreach (float sz in signOpts)
                    {
                        // Transform all ref verts with this candidate
                        // Then for each sample Unity vert, find nearest
                        float totalDist = 0f;
                        for (int s = 0; s < sampleCount; s++)
                        {
                            float bestSqDist = float.MaxValue;
                            for (int r = 0; r < refVerts.Length; r++)
                            {
                                float rx = refVerts[r][perm[0]] * sx;
                                float ry = refVerts[r][perm[1]] * sy;
                                float rz = refVerts[r][perm[2]] * sz;
                                float dx = samples[s].x - rx;
                                float dy = samples[s].y - ry;
                                float dz = samples[s].z - rz;
                                float sqd = dx * dx + dy * dy + dz * dz;
                                if (sqd < bestSqDist) bestSqDist = sqd;
                            }
                            totalDist += bestSqDist;
                            if (totalDist >= bestTotalDist) break; // Early exit
                        }

                        if (totalDist < bestTotalDist)
                        {
                            bestTotalDist = totalDist;
                            coordSwizzle = new[] { perm[0], perm[1], perm[2] };
                            coordSigns = new Vector3(sx, sy, sz);
                        }
                    }
        }

        Debug.Log($"[VertexMapper] Best transform: swizzle=[{coordSwizzle[0]},{coordSwizzle[1]}," +
                  $"{coordSwizzle[2]}], signs=({coordSigns.x},{coordSigns.y},{coordSigns.z}), " +
                  $"sample error={Mathf.Sqrt(bestTotalDist / sampleCount):F6}");
    }

    /// <summary>
    /// Applies the discovered coordinate transform to a single vertex.
    /// Use this at runtime to convert decoder output -> Unity coords.
    /// </summary>
    public Vector3 ApplyTransform(Vector3 v)
    {
        return new Vector3(
            v[coordSwizzle[0]] * coordSigns.x,
            v[coordSwizzle[1]] * coordSigns.y,
            v[coordSwizzle[2]] * coordSigns.z
        );
    }

    /// <summary>
    /// Parses a .bytes file with format: [ndim:i32][dims:i32xN][data:f32 row-major]
    /// and returns as Vector3[] (expects shape (N, 3)).
    /// </summary>
    private Vector3[] LoadBytesAsVec3(byte[] data)
    {
        using (var ms = new MemoryStream(data))
        using (var br = new BinaryReader(ms))
        {
            int ndim = br.ReadInt32();
            if (ndim != 2)
            {
                Debug.LogError($"[VertexMapper] Expected 2D array, got {ndim}D");
                return null;
            }
            int rows = br.ReadInt32();
            int cols = br.ReadInt32();
            if (cols != 3)
            {
                Debug.LogError($"[VertexMapper] Expected 3 columns, got {cols}");
                return null;
            }

            Vector3[] result = new Vector3[rows];
            for (int i = 0; i < rows; i++)
            {
                float x = br.ReadSingle();
                float y = br.ReadSingle();
                float z = br.ReadSingle();
                result[i] = new Vector3(x, y, z);
            }
            return result;
        }
    }

    private void SaveDecoderIndex()
    {
#if UNITY_EDITOR
        string path = "Assets/Mesh/decoderIndex.bytes";
        string fullPath = Path.Combine(Application.dataPath, "..", path);

        using (var fs = new FileStream(fullPath, FileMode.Create))
        using (var bw = new BinaryWriter(fs))
        {
            bw.Write(decoderIndex.Length);
            for (int i = 0; i < decoderIndex.Length; i++)
                bw.Write(decoderIndex[i]);
        }

        Debug.Log($"[VertexMapper] Saved decoderIndex ({decoderIndex.Length} entries) -> {path}");
        UnityEditor.AssetDatabase.Refresh();
#else
        Debug.LogWarning("[VertexMapper] Cannot save decoderIndex at runtime " +
                         "(Editor-only feature).");
#endif
    }
}
