using UnityEngine;
using Unity.InferenceEngine;
using System.Text;
using System.IO;
using System;
using System.Diagnostics;
using System.Collections.Generic;
using Debug = UnityEngine.Debug;

/// <summary>
/// Chapter 5 runtime benchmark for the deployed real-time system. Attach to a
/// GameObject, assign the exported decoder ONNX models and their expanded latent
/// .bytes, then in Play mode:
///   press B  -> synthesis-latency benchmark (per decoder, warm-up discarded,
///               high-resolution timing of SetInput + Schedule + ReadbackAndClone),
///   press F  -> arm a playback-FPS window (samples frame times, reports avg + 1% low).
/// Both write a dated log to  &lt;project&gt;/runtime_logs/  for citation in the thesis.
///
/// This is a measurement harness only; it uses its own Sentis worker so timing is
/// not affected by the rest of the scene. Run it in a STANDALONE BUILD for the
/// submitted numbers (Editor adds overhead); the log records where it ran.
/// </summary>
public class RuntimeBenchmark : MonoBehaviour
{
    [Serializable]
    public class DecoderCase
    {
        public string name;
        public ModelAsset model;
        public TextAsset latent;             // expanded (1, T, 80)
        public MotionType categoryType = MotionType.Walk; // used only if the model needs a category
        public bool isCategories = false;    // true -> also feed a one-hot category_input
    }

    [Header("Decoders to benchmark (assign the exported ONNX + expanded latents)")]
    public List<DecoderCase> cases = new List<DecoderCase>();

    [Header("Synthesis-latency settings")]
    [Tooltip("Warm-up iterations discarded before timing (JIT / shader compile / first-alloc).")]
    public int warmupIters = 20;
    [Tooltip("Timed iterations per decoder.")]
    public int timedIters = 200;
    public KeyCode benchKey = KeyCode.B;

    [Header("Playback-FPS settings")]
    [Tooltip("Seconds to sample frame times when armed with the FPS key.")]
    public float fpsWindowSeconds = 5f;
    public KeyCode fpsKey = KeyCode.F;

    // VERTS is hardcoded to the Paladin mesh (7825 verts) instead of being read
    // from the decoder output shape, so a different mesh has to change this by hand.
    private const int VERTS = 7825;

    // FPS sampling state
    private bool _fpsSampling;
    private float _fpsElapsed;
    private readonly List<float> _frameMs = new List<float>();

    void Update()
    {
        if (Input.GetKeyDown(benchKey)) RunLatencyBenchmark();
        if (Input.GetKeyDown(fpsKey)) ArmFpsWindow();
        if (_fpsSampling) SampleFps();
    }

    // Latency benchmark
    private void RunLatencyBenchmark()
    {
        var log = new StringBuilder();
        void L(string s) { Debug.Log(s); log.AppendLine(s); }

        L($"[RuntimeBenchmark] Synthesis latency | {DateTime.Now:yyyy-MM-dd HH:mm:ss} | " +
          $"{(Application.isEditor ? "EDITOR (has overhead)" : "STANDALONE BUILD")} | " +
          $"backend GPUCompute | warmup {warmupIters} | timed {timedIters}");
        L($"[RuntimeBenchmark] device: {SystemInfo.graphicsDeviceName} ({SystemInfo.graphicsDeviceType})");
        L("| Decoder | T | median ms | mean ms | p95 ms | min ms | per-frame ms (median) |");
        L("|---|---:|---:|---:|---:|---:|---:|");

        foreach (var c in cases)
        {
            if (c == null || c.model == null || c.latent == null)
            {
                L($"| {(c != null ? c.name : "null")} | SKIP (missing model/latent) | | | | | |");
                continue;
            }

            var model = ModelLoader.Load(c.model);
            var worker = new Worker(model, BackendType.GPUCompute);
            var latent = LatentVectorLoader.LoadFromBytes(c.latent);
            int T = latent.shape[1];

            Tensor<float> category = null;
            if (c.isCategories)
                category = CategoryHelper.GetCategoryTensor(c.categoryType);

            // Warm-up (not timed)
            for (int i = 0; i < warmupIters; i++)
                RunOnce(worker, latent, category);

            // Timed
            var samples = new double[timedIters];
            for (int i = 0; i < timedIters; i++)
            {
                var sw = Stopwatch.StartNew();
                RunOnce(worker, latent, category);
                sw.Stop();
                samples[i] = sw.Elapsed.TotalMilliseconds;
            }

            Array.Sort(samples);
            double median = samples[timedIters / 2];
            double mean = 0; foreach (var s in samples) mean += s; mean /= timedIters;
            double p95 = samples[(int)(0.95 * (timedIters - 1))];
            double min = samples[0];
            L($"| {c.name} | {T} | {median:F3} | {mean:F3} | {p95:F3} | {min:F3} | {median / T:F4} |");

            latent.Dispose();
            category?.Dispose();
            worker.Dispose();
        }

        L("[RuntimeBenchmark] Note: latency = SetInput + Schedule + ReadbackAndClone (full synchronous synthesis of a clip).");
        WriteLog("RuntimeLatency", log);
    }

    private void RunOnce(Worker worker, Tensor<float> latent, Tensor<float> category)
    {
        worker.SetInput("latent_input", latent);
        if (category != null) worker.SetInput("category_input", category);
        worker.Schedule();
        var outGPU = worker.PeekOutput("mesh_vertices") as Tensor<float>;
        var outCPU = outGPU.ReadbackAndClone();   // forces GPU sync -> full synthesis cost
        outCPU.Dispose();
    }

    // FPS sampling
    private void ArmFpsWindow()
    {
        _fpsSampling = true;
        _fpsElapsed = 0f;
        _frameMs.Clear();
        Debug.Log($"[RuntimeBenchmark] Sampling playback FPS for {fpsWindowSeconds:F0}s...");
    }

    private void SampleFps()
    {
        float ms = Time.unscaledDeltaTime * 1000f;
        _frameMs.Add(ms);
        _fpsElapsed += Time.unscaledDeltaTime;
        if (_fpsElapsed < fpsWindowSeconds) return;

        _fpsSampling = false;
        if (_frameMs.Count < 2) { Debug.LogWarning("[RuntimeBenchmark] Too few frames."); return; }

        var arr = _frameMs.ToArray();
        Array.Sort(arr);                       // ascending frame time
        double meanMs = 0; foreach (var m in arr) meanMs += m; meanMs /= arr.Length;
        double avgFps = 1000.0 / meanMs;
        // 1% low = mean FPS of the slowest 1% of frames (largest frame times)
        int n1 = Mathf.Max(1, arr.Length / 100);
        double slowMs = 0; for (int i = arr.Length - n1; i < arr.Length; i++) slowMs += arr[i];
        slowMs /= n1;
        double onePctLow = 1000.0 / slowMs;

        var log = new StringBuilder();
        void L(string s) { Debug.Log(s); log.AppendLine(s); }
        L($"[RuntimeBenchmark] Playback FPS | {DateTime.Now:yyyy-MM-dd HH:mm:ss} | " +
          $"{(Application.isEditor ? "EDITOR (has overhead)" : "STANDALONE BUILD")} | " +
          $"frames sampled {arr.Length} over {fpsWindowSeconds:F0}s");
        L($"[RuntimeBenchmark] device: {SystemInfo.graphicsDeviceName}; vSync={QualitySettings.vSyncCount}; targetFrameRate={Application.targetFrameRate}");
        L($"[RuntimeBenchmark] average FPS {avgFps:F1} (mean frame {meanMs:F2} ms) | 1% low FPS {onePctLow:F1}");
        L("[RuntimeBenchmark] Note: playback FPS is scene render rate; set vSync=0 for an uncapped measurement.");
        WriteLog("RuntimeFPS", log);
    }

    // Log writing utility
    private void WriteLog(string tag, StringBuilder log)
    {
        try
        {
            string dir = Path.Combine(Application.dataPath, "..", "runtime_logs");
            Directory.CreateDirectory(dir);
            string stamp = DateTime.Now.ToString("yyyy-MM-dd_HHmmss");
            string mode = Application.isEditor ? "editor" : "build";
            string file = Path.Combine(dir, $"{tag}_{mode}_{stamp}.txt");
            File.WriteAllText(file, log.ToString());
            Debug.Log($"[RuntimeBenchmark] Saved {Path.GetFullPath(file)}");
        }
        catch (Exception e)
        {
            Debug.LogWarning($"[RuntimeBenchmark] Could not write log: {e.Message}");
        }
    }
}
