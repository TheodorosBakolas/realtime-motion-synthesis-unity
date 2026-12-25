using UnityEngine;
using UnityEngine.UI;
using Unity.InferenceEngine;
using Debug = UnityEngine.Debug;

/// <summary>
/// Motion Control UI (multi-character crowd demo).
/// Builds a full UGUI Canvas at runtime and drives a <see cref="MultiCharacterController"/>:
///   per-character decoder + blend-weight selection, an active-character switcher,
///   crowd-wide transport (Synthesize/Play/Pause/Stop All), and an "Apply to All" shortcut.
///   The top-right render-FPS overlay is global.
///
/// Setup:
///   1. Attach to any GameObject (e.g. UIController).
///   2. Assign the shared decoderInference reference.
///   3. Assign all 5 decoder model assets and all 8 expanded latent assets.
///   4. Optionally add a MultiCharacterController to the scene to tune character count /
///      layout; otherwise one is created automatically with defaults.
///   5. Press Play.
/// </summary>
public class MotionControlUI : MonoBehaviour
{
    [Header("Core References")]
    public DecoderInference decoderInference;
    [Tooltip("Auto-found (or auto-created with defaults) at startup if left unassigned.")]
    public MultiCharacterController multiController;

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
    // UI elements
    private Canvas _canvas;
    private Slider[] _weightSliders = new Slider[4];
    private Text[] _weightLabels = new Text[4];
    private Text _decoderLabel;
    private readonly string[] _decoderOptions = { "Walk", "Jump", "Turn", "LookOverShoulder", "Categories" };
    private Text _charLabel; // "Character i/N" selector label
    private Button _synthesizeBtn;
    private Button _playPauseBtn;
    private Button _stopBtn;
    private Slider _scrubSlider;
    private InputField _fpsInput;
    private Text _statusText;
    private Text _playPauseLabel;
    private Text _fpsDisplayText;

    private bool _scrubbing;
    private readonly string[] _motionNames = { "Walk", "Jump", "Turn", "LookOverShoulder" };
    private string _lastStatusText; // avoids rebuilding the status label every frame

    private const float MessageSeconds = 3f;
    private float _messageUntil;    // until then the status label keeps showing a message

    // FPS tracking (Afterburner-style: current / avg / 1% low / 0.1% low)
    private const int FrameSampleCapacity = 1000;     // rolling window of frametimes
    private readonly float[] _frameTimes = new float[FrameSampleCapacity]; // ms, circular
    private int _frameSampleCount = 0;                 // valid samples (caps at capacity)
    private int _frameWriteIndex = 0;                  // circular write pointer
    private float _displayRefreshTimer = 0f;
    private const float DisplayRefreshInterval = 0.25f; // refresh text 4x/sec
    private float[] _sortScratch = new float[FrameSampleCapacity]; // reused sort buffer
    // After the app regains focus, the first frame's unscaledDeltaTime spans the
    // entire time spent unfocused. Skip that one sample so it doesn't poison the
    // 1% / 0.1% low stats.
    private bool _skipNextFrameSample = false;

    private void ValidateReferences()
    {
        ModelAsset[] models = { decoderWalk, decoderJump, decoderTurn, decoderLookOverShoulder };
        TextAsset[] latents = { latentWalk, latentJump, latentTurn, latentLookOverShoulder };
        TextAsset[] catLats = { catLatentWalk, catLatentJump, catLatentTurn, catLatentLookOverShoulder };

        for (int i = 0; i < 4; i++)
        {
            if (models[i] == null) Debug.LogWarning($"[MotionControlUI] decoder{_motionNames[i]} not assigned!");
            if (latents[i] == null) Debug.LogWarning($"[MotionControlUI] latent{_motionNames[i]} not assigned!");
            if (catLats[i] == null) Debug.LogWarning($"[MotionControlUI] catLatent{_motionNames[i]} not assigned!");
        }
        if (decoderCategories == null) Debug.LogWarning("[MotionControlUI] decoderCategories not assigned!");
    }

    void Start()
    {
        // Keep the player loop (and animation playback) running when the window
        // loses focus; Unity pauses it by default. Works in editor and builds.
        Application.runInBackground = true;

        BuildUI();

        if (decoderInference == null)
        {
            Debug.LogError("[MotionControlUI] Assign decoderInference.");
            return;
        }

        if (multiController == null)
            multiController = FindAnyObjectByType<MultiCharacterController>();
        if (multiController == null)
        {
            multiController = gameObject.AddComponent<MultiCharacterController>();
            Debug.Log("[MotionControlUI] No MultiCharacterController found; added one with defaults. " +
                      "Add it to a GameObject to customize character count / layout.");
        }

        multiController.Build(decoderInference, BuildDecoderAssets());
        RefreshWidgetsFromActive();

        EnsureCameraController();

        ValidateReferences();
        Debug.Log("[MotionControlUI] UI initialized.");
    }

    /// <summary>
    /// Ensures the main camera has a <see cref="FreeCameraController"/> so the user can fly
    /// around with the keyboard/mouse. Caches the (possibly reframed) start pose for Reset.
    /// </summary>
    private void EnsureCameraController()
    {
        Camera cam = Camera.main;
        if (cam == null) return;

        var fly = cam.GetComponent<FreeCameraController>();
        if (fly == null)
        {
            fly = cam.gameObject.AddComponent<FreeCameraController>();
            Debug.Log("[MotionControlUI] Added FreeCameraController to Main Camera " +
                      "(WASD move, E/Q up-down, hold right-mouse to look, R to reset).");
        }
        fly.CacheStartPose(); // capture pose after any MultiCharacterController reframe
    }

    void Update()
    {
        CharacterInstance c = multiController != null ? multiController.Active : null;

        // Update status text for the active character. Only assign when the string
        // actually changes - reassigning Text.text every frame allocates a new string
        // and forces a UI canvas rebuild, producing steady GC pressure.
        if (c != null && _statusText != null && Time.unscaledTime >= _messageUntil)
        {
            string state = c.IsPlaying ? "Playing" : "Stopped";
            string status = $"Char {multiController.ActiveIndex + 1}/{multiController.Count} | " +
                            $"{state} | Frame {c.CurrentFrame}/{c.TotalFrames}";
            if (status != _lastStatusText)
            {
                _statusText.text = status;
                _lastStatusText = status;
            }
        }

        // Update scrub slider to match the active character's frame (unless dragging).
        if (c != null && _scrubSlider != null && !_scrubbing && c.TotalFrames > 0)
            ShowFrame(c);

        if (c != null && _playPauseLabel != null)
            _playPauseLabel.text = c.IsPlaying ? "Pause" : "Play";

        // Render FPS overlay is global (independent of characters).
        UpdateFpsDisplay();
    }

    /// <summary>Shows a message in the status label for a few seconds.</summary>
    private void ShowMessage(string message)
    {
        _statusText.text = message;
        _lastStatusText = message;
        _messageUntil = Time.unscaledTime + MessageSeconds;
    }

    /// <summary>
    /// Moves the scrub slider to the character's current frame. Lowering maxValue below
    /// the slider's value counts as a change by the user and would jump to the last
    /// frame, so the slider goes to 0 first.
    /// </summary>
    private void ShowFrame(CharacterInstance c)
    {
        float lastFrame = Mathf.Max(1, c.TotalFrames - 1);
        if (_scrubSlider.maxValue != lastFrame)
        {
            _scrubSlider.SetValueWithoutNotify(0f);
            _scrubSlider.maxValue = lastFrame;
        }
        _scrubSlider.SetValueWithoutNotify(c.CurrentFrame);
    }

    private void OnApplicationFocus(bool hasFocus)
    {
        // On regaining focus, the next frame's delta time is huge - flag it to be
        // skipped by the FPS sampler.
        if (hasFocus) _skipNextFrameSample = true;
    }

    private void UpdateFpsDisplay()
    {
        if (_fpsDisplayText == null) return;

        // Discard the first frame after a focus regain (its frametime spans the
        // whole unfocused period and would skew the low-percentile stats).
        if (_skipNextFrameSample)
        {
            _skipNextFrameSample = false;
            _displayRefreshTimer = 0f;
            return;
        }

        // Record this frame's present-to-present interval (unscaled so Time.timeScale
        // / pausing does not distort it). This is the same metric Afterburner uses.
        float dtMs = Time.unscaledDeltaTime * 1000f;
        _frameTimes[_frameWriteIndex] = dtMs;
        _frameWriteIndex = (_frameWriteIndex + 1) % FrameSampleCapacity;
        if (_frameSampleCount < FrameSampleCapacity) _frameSampleCount++;

        // Instant FPS from the latest frame.
        float curFps = dtMs > 0f ? 1000f / dtMs : 0f;

        // Only recompute the (expensive) percentile stats a few times per second so
        // the text stays readable and we avoid sorting every frame.
        _displayRefreshTimer += Time.unscaledDeltaTime;
        if (_displayRefreshTimer < DisplayRefreshInterval && _frameSampleCount > 1) return;
        _displayRefreshTimer = 0f;

        int n = _frameSampleCount;
        System.Array.Copy(_frameTimes, _sortScratch, n);
        System.Array.Sort(_sortScratch, 0, n); // ascending frametime (fastest frames first)

        // Average FPS over the whole window.
        float sum = 0f;
        for (int i = 0; i < n; i++) sum += _sortScratch[i];
        float avgMs = sum / n;
        float avgFps = avgMs > 0f ? 1000f / avgMs : 0f;

        // 1% low / 0.1% low = average FPS of the slowest 1% / 0.1% of frames
        // (largest frametimes, which sit at the end of the ascending array).
        float low1Fps = LowPercentileFps(_sortScratch, n, 0.01f);
        float low01Fps = LowPercentileFps(_sortScratch, n, 0.001f);

        _fpsDisplayText.text =
            $"<b>FPS</b>     {curFps,5:F0}\n" +
            $"avg     {avgFps,5:F0}\n" +
            $"1% low  {low1Fps,5:F0}\n" +
            $"0.1% low{low01Fps,5:F0}";
    }

    /// <summary>
    /// Average FPS of the slowest <paramref name="fraction"/> of frames
    /// (e.g. 0.01 = "1% low"). Matches the MSI Afterburner / CapFrameX definition.
    /// </summary>
    private static float LowPercentileFps(float[] sortedAscending, int count, float fraction)
    {
        if (count <= 0) return 0f;
        int k = Mathf.Max(1, Mathf.RoundToInt(count * fraction));
        float sum = 0f;
        for (int i = count - k; i < count; i++) sum += sortedAscending[i]; // slowest frames
        float avgMs = sum / k;
        return avgMs > 0f ? 1000f / avgMs : 0f;
    }

    //
    // UI Construction
    //

    private void BuildUI()
    {
        // Canvas
        var canvasGO = new GameObject("MotionControlCanvas");
        _canvas = canvasGO.AddComponent<Canvas>();
        _canvas.renderMode = RenderMode.ScreenSpaceOverlay;
        _canvas.sortingOrder = 100;
        canvasGO.AddComponent<CanvasScaler>().uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        canvasGO.GetComponent<CanvasScaler>().referenceResolution = new Vector2(1920, 1080);
        canvasGO.AddComponent<GraphicRaycaster>();

        // Check for EventSystem
        var eventSystem = FindAnyObjectByType<UnityEngine.EventSystems.EventSystem>();
        if (eventSystem == null)
        {
            var esGO = new GameObject("EventSystem");
            eventSystem = esGO.AddComponent<UnityEngine.EventSystems.EventSystem>();
            esGO.AddComponent<UnityEngine.EventSystems.StandaloneInputModule>();
        }
        // The keyboard flies the camera. Without this, the same keys would also move the
        // slider clicked last, and Space would press the last button again.
        eventSystem.sendNavigationEvents = false;

        // Panel background
        var panel = CreatePanel(canvasGO.transform, "Panel",
            new Vector2(0f, 0.5f), new Vector2(0f, 0.5f), // left-center anchor
            new Vector2(340, 700), new Vector2(180, 0));

        float y = 320f; // Start from top of panel

        // Title
        CreateLabel(panel.transform, "Title", "Motion Synthesis", 18, FontStyle.Bold,
            new Vector2(0, y));
        y -= 35f;

        //  Character Selector (switch the active character)
        var charPrevBtn = CreateButton(panel.transform, "CharPrev", "<",
            new Vector2(-120, y), new Vector2(30, 25), new Color(0.4f, 0.4f, 0.4f));
        charPrevBtn.onClick.AddListener(OnPrevChar);

        _charLabel = CreateLabel(panel.transform, "CharLabel", "Character 1/1",
            15, FontStyle.Bold, new Vector2(0, y));

        var charNextBtn = CreateButton(panel.transform, "CharNext", ">",
            new Vector2(120, y), new Vector2(30, 25), new Color(0.4f, 0.4f, 0.4f));
        charNextBtn.onClick.AddListener(OnNextChar);
        y -= 35f;

        // Copy the active character's decoder + weights onto every character.
        var applyAllBtn = CreateButton(panel.transform, "ApplyAllBtn", "Apply settings to All",
            new Vector2(0, y), new Vector2(200, 28), new Color(0.45f, 0.45f, 0.2f));
        applyAllBtn.onClick.AddListener(OnApplyAll);
        y -= 40f;

        //  Weight Sliders
        for (int i = 0; i < 4; i++)
        {
            CreateLabel(panel.transform, $"Label_{_motionNames[i]}", _motionNames[i], 14, FontStyle.Normal,
                new Vector2(-40, y));

            _weightLabels[i] = CreateLabel(panel.transform, $"WeightVal_{i}", "0.00", 12, FontStyle.Normal,
                new Vector2(120, y));

            _weightSliders[i] = CreateSlider(panel.transform, $"Slider_{_motionNames[i]}",
                new Vector2(40, y - 20), new Vector2(200, 20), 0f, 1f, i == 0 ? 1f : 0f);

            int idx = i; // capture for closure
            _weightSliders[i].onValueChanged.AddListener(_ => OnWeightChanged(idx));

            y -= 50f;
        }

        //  Decoder Selector
        CreateLabel(panel.transform, "DecoderTitle", "Decoder:", 14, FontStyle.Normal,
            new Vector2(-80, y));

        var prevBtn = CreateButton(panel.transform, "DecoderPrev", "<",
            new Vector2(20, y), new Vector2(30, 25), new Color(0.4f, 0.4f, 0.4f));
        prevBtn.onClick.AddListener(() => OnDecoderChange(-1));

        _decoderLabel = CreateLabel(panel.transform, "DecoderName",
            _decoderOptions[CharacterInstance.CATEGORIES_DECODER],
            14, FontStyle.Bold, new Vector2(80, y));

        var nextBtn = CreateButton(panel.transform, "DecoderNext", ">",
            new Vector2(140, y), new Vector2(30, 25), new Color(0.4f, 0.4f, 0.4f));
        nextBtn.onClick.AddListener(() => OnDecoderChange(1));
        y -= 40f;

        //  Synthesize Buttons
        _synthesizeBtn = CreateButton(panel.transform, "SynthesizeBtn", "Synthesize (this char)",
            new Vector2(0, y), new Vector2(200, 32), new Color(0.2f, 0.6f, 0.2f));
        _synthesizeBtn.onClick.AddListener(OnSynthesize);
        y -= 38f;

        var synthAllBtn = CreateButton(panel.transform, "SynthesizeAllBtn", "Synthesize ALL",
            new Vector2(0, y), new Vector2(200, 30), new Color(0.2f, 0.5f, 0.3f));
        synthAllBtn.onClick.AddListener(OnSynthesizeAll);
        y -= 46f;

        //  Playback Controls
        CreateLabel(panel.transform, "PlaybackTitle", "Playback", 16, FontStyle.Bold,
            new Vector2(0, y));
        y -= 30f;

        // Play/Pause + Stop
        _playPauseBtn = CreateButton(panel.transform, "PlayPauseBtn", "Play",
            new Vector2(-55, y), new Vector2(90, 30), new Color(0.3f, 0.5f, 0.7f));
        _playPauseLabel = _playPauseBtn.GetComponentInChildren<Text>();
        _playPauseBtn.onClick.AddListener(OnPlayPause);

        _stopBtn = CreateButton(panel.transform, "StopBtn", "Stop",
            new Vector2(55, y), new Vector2(90, 30), new Color(0.7f, 0.3f, 0.3f));
        _stopBtn.onClick.AddListener(OnStop);
        y -= 38f;

        // Crowd-wide transport.
        var playAllBtn = CreateButton(panel.transform, "PlayAllBtn", "Play All",
            new Vector2(-75, y), new Vector2(70, 28), new Color(0.25f, 0.45f, 0.6f));
        playAllBtn.onClick.AddListener(OnPlayAll);

        var pauseAllBtn = CreateButton(panel.transform, "PauseAllBtn", "Pause All",
            new Vector2(0, y), new Vector2(70, 28), new Color(0.4f, 0.4f, 0.5f));
        pauseAllBtn.onClick.AddListener(OnPauseAll);

        var stopAllBtn = CreateButton(panel.transform, "StopAllBtn", "Stop All",
            new Vector2(75, y), new Vector2(70, 28), new Color(0.6f, 0.3f, 0.3f));
        stopAllBtn.onClick.AddListener(OnStopAll);
        y -= 38f;

        // Animation playback rate (frames of the .npy clip shown per second),
        // distinct from the render FPS counter in the top-right overlay.
        CreateLabel(panel.transform, "FPSLabel", "Anim FPS:", 14, FontStyle.Normal,
            new Vector2(-80, y));
        _fpsInput = CreateInputField(panel.transform, "FPSInput", "30",
            new Vector2(20, y), new Vector2(60, 25));
        _fpsInput.contentType = InputField.ContentType.DecimalNumber;
        _fpsInput.onEndEdit.AddListener(OnFpsChanged);
        y -= 35f;

        // Scrub slider
        CreateLabel(panel.transform, "ScrubLabel", "Frame:", 14, FontStyle.Normal,
            new Vector2(-80, y));
        _scrubSlider = CreateSlider(panel.transform, "ScrubSlider",
            new Vector2(30, y), new Vector2(180, 20), 0f, 1f, 0f);
        _scrubSlider.wholeNumbers = true;
        _scrubSlider.onValueChanged.AddListener(OnScrub);
        y -= 35f;

        // Status text
        _statusText = CreateLabel(panel.transform, "StatusText", "Ready", 13, FontStyle.Italic,
            new Vector2(0, y));

        // Initialize weight labels
        for (int i = 0; i < 4; i++)
            OnWeightChanged(i);

        // FPS Display Panel (top-right) - Afterburner-style stats
        var fpsPanel = CreatePanel(canvasGO.transform, "FpsPanel",
            new Vector2(1f, 1f), new Vector2(1f, 1f),  // top-right anchor
            new Vector2(150, 92), new Vector2(-85, -56));

        _fpsDisplayText = CreateLabel(fpsPanel, "FpsText",
            "FPS       60\navg       60\n1% low    60\n0.1% low  60", 13, FontStyle.Normal,
            new Vector2(0, 0));
        _fpsDisplayText.alignment = TextAnchor.MiddleLeft;
        _fpsDisplayText.supportRichText = true;
        _fpsDisplayText.color = new Color(0.4f, 1f, 0.4f); // Bright green
        // Stretch the text inside the panel with a small left margin.
        var fpsRT = _fpsDisplayText.GetComponent<RectTransform>();
        fpsRT.anchorMin = Vector2.zero;
        fpsRT.anchorMax = Vector2.one;
        fpsRT.offsetMin = new Vector2(10, 0);
        fpsRT.offsetMax = new Vector2(-6, 0);

        // Quit button (bottom-right corner) - closes the application.
        var quitPanel = CreatePanel(canvasGO.transform, "QuitPanel",
            new Vector2(1f, 0f), new Vector2(1f, 0f),   // bottom-right anchor
            new Vector2(110, 40), new Vector2(-65, 30));
        var quitBtn = CreateButton(quitPanel.transform, "QuitBtn", "Quit",
            Vector2.zero, new Vector2(100, 32), new Color(0.6f, 0.15f, 0.15f, 1f));
        var quitRT = quitBtn.GetComponent<RectTransform>();
        quitRT.anchorMin = Vector2.zero;
        quitRT.anchorMax = Vector2.one;
        quitRT.offsetMin = new Vector2(4, 4);
        quitRT.offsetMax = new Vector2(-4, -4);
        quitBtn.onClick.AddListener(OnQuit);
    }

    //
    // UI Callbacks
    //

    private void OnWeightChanged(int idx)
    {
        if (_weightLabels[idx] != null)
            _weightLabels[idx].text = _weightSliders[idx].value.ToString("F2");

        CharacterInstance c = multiController != null ? multiController.Active : null;
        if (c != null)
            c.Weights[idx] = _weightSliders[idx].value;
    }

    private void OnDecoderChange(int dir)
    {
        CharacterInstance c = multiController != null ? multiController.Active : null;
        if (c == null) return;

        int n = _decoderOptions.Length;
        c.SelectedDecoder = (c.SelectedDecoder + dir + n) % n;
        _decoderLabel.text = _decoderOptions[c.SelectedDecoder];
    }

    private void OnSynthesize()
    {
        if (multiController == null) return;

        multiController.SynthesizeActive();
        CharacterInstance c = multiController.Active;
        if (c != null) ShowMessage(c.LastStatus);
    }

    private void OnSynthesizeAll()
    {
        if (multiController == null) return;

        int done = multiController.SynthesizeAll();
        ShowMessage($"Synthesized {done} of {multiController.Count} character(s)");
    }

    private void OnQuit()
    {
        Debug.Log("[MotionControlUI] Quit requested.");
#if UNITY_EDITOR
        UnityEditor.EditorApplication.isPlaying = false;   // stop Play mode in the editor
#else
        Application.Quit();                                 // close the standalone build
#endif
    }

    //  Active-character selection

    private void OnPrevChar()
    {
        if (multiController == null) return;
        multiController.PrevActive();
        RefreshWidgetsFromActive();
    }

    private void OnNextChar()
    {
        if (multiController == null) return;
        multiController.NextActive();
        RefreshWidgetsFromActive();
    }

    private void OnApplyAll()
    {
        if (multiController == null) return;
        multiController.ApplyActiveSettingsToAll();
        ShowMessage("Applied active settings to all characters");
    }

    //  Crowd-wide transport

    private void OnPlayAll()
    {
        if (multiController == null) return;
        multiController.PlayAll();
    }

    private void OnPauseAll()
    {
        if (multiController == null) return;
        multiController.PauseAll();
    }

    private void OnStopAll()
    {
        if (multiController == null) return;
        multiController.StopAll();
    }

    /// <summary>
    /// Packages this component's serialized decoder/latent assets into a shared bundle
    /// for the MultiCharacterController / CharacterInstance synthesis path.
    /// </summary>
    private DecoderAssets BuildDecoderAssets()
    {
        return new DecoderAssets
        {
            decoderWalk = decoderWalk,
            decoderJump = decoderJump,
            decoderTurn = decoderTurn,
            decoderLookOverShoulder = decoderLookOverShoulder,
            decoderCategories = decoderCategories,
            latentWalk = latentWalk,
            latentJump = latentJump,
            latentTurn = latentTurn,
            latentLookOverShoulder = latentLookOverShoulder,
            catLatentWalk = catLatentWalk,
            catLatentJump = catLatentJump,
            catLatentTurn = catLatentTurn,
            catLatentLookOverShoulder = catLatentLookOverShoulder,
        };
    }

    /// <summary>
    /// Repopulates the UI widgets (character label, weight sliders, decoder label,
    /// scrub range) from the currently active character's state.
    /// </summary>
    private void RefreshWidgetsFromActive()
    {
        CharacterInstance c = multiController != null ? multiController.Active : null;

        if (_charLabel != null && multiController != null)
            _charLabel.text = $"Character {multiController.ActiveIndex + 1}/{multiController.Count}";

        if (c == null) return;

        for (int i = 0; i < 4; i++)
        {
            if (_weightSliders[i] != null)
                _weightSliders[i].SetValueWithoutNotify(c.Weights[i]);
            if (_weightLabels[i] != null)
                _weightLabels[i].text = c.Weights[i].ToString("F2");
        }

        if (_decoderLabel != null)
            _decoderLabel.text = _decoderOptions[Mathf.Clamp(c.SelectedDecoder, 0, _decoderOptions.Length - 1)];

        if (_scrubSlider != null)
            ShowFrame(c);
    }

    private void OnPlayPause()
    {
        CharacterInstance c = multiController != null ? multiController.Active : null;
        if (c == null) return;

        if (c.IsPlaying) c.Pause();
        else c.Play();
    }

    private void OnStop()
    {
        CharacterInstance c = multiController != null ? multiController.Active : null;
        if (c == null) return;
        c.Stop();
    }

    private void OnFpsChanged(string val)
    {
        if (multiController == null) return;
        if (float.TryParse(val, System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out float fps))
        {
            fps = Mathf.Clamp(fps, 1f, 120f);
            _fpsInput.SetTextWithoutNotify(fps.ToString(System.Globalization.CultureInfo.InvariantCulture));
            multiController.SetFpsAll(fps);
            Debug.Log($"[MotionControlUI] Anim FPS set to {fps} (all characters)");
        }
    }

    private void OnScrub(float val)
    {
        CharacterInstance c = multiController != null ? multiController.Active : null;
        if (c == null || c.TotalFrames == 0) return;
        _scrubbing = true;
        c.SetFrame((int)val);
        _scrubbing = false;
    }

    //
    // UI Factory Helpers
    //

    private RectTransform CreatePanel(Transform parent, string name,
        Vector2 anchorMin, Vector2 anchorMax, Vector2 size, Vector2 pos)
    {
        var go = new GameObject(name, typeof(RectTransform), typeof(CanvasRenderer), typeof(Image));
        go.transform.SetParent(parent, false);
        var rt = go.GetComponent<RectTransform>();
        rt.anchorMin = anchorMin;
        rt.anchorMax = anchorMax;
        rt.sizeDelta = size;
        rt.anchoredPosition = pos;

        var img = go.GetComponent<Image>();
        img.color = new Color(0.15f, 0.15f, 0.15f, 0.9f);

        return rt;
    }

    private Text CreateLabel(Transform parent, string name, string text,
        int fontSize, FontStyle style, Vector2 pos)
    {
        var go = new GameObject(name, typeof(RectTransform), typeof(CanvasRenderer), typeof(Text));
        go.transform.SetParent(parent, false);
        var rt = go.GetComponent<RectTransform>();
        rt.anchoredPosition = pos;
        rt.sizeDelta = new Vector2(280, 25);

        var t = go.GetComponent<Text>();
        t.text = text;
        t.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        t.fontSize = fontSize;
        t.fontStyle = style;
        t.color = Color.white;
        t.alignment = TextAnchor.MiddleCenter;
        // Labels are passive: never let them intercept pointer input, otherwise a
        // wide label can sit on top of nearby buttons (e.g. the character < > arrows)
        // and silently swallow their clicks.
        t.raycastTarget = false;
        return t;
    }

    private Slider CreateSlider(Transform parent, string name,
        Vector2 pos, Vector2 size, float min, float max, float value)
    {
        var go = new GameObject(name, typeof(RectTransform), typeof(Slider));
        go.transform.SetParent(parent, false);
        var rt = go.GetComponent<RectTransform>();
        rt.anchoredPosition = pos;
        rt.sizeDelta = size;

        // Background
        var bg = new GameObject("Background", typeof(RectTransform), typeof(CanvasRenderer), typeof(Image));
        bg.transform.SetParent(go.transform, false);
        var bgRT = bg.GetComponent<RectTransform>();
        bgRT.anchorMin = Vector2.zero;
        bgRT.anchorMax = Vector2.one;
        bgRT.sizeDelta = Vector2.zero;
        bg.GetComponent<Image>().color = new Color(0.3f, 0.3f, 0.3f);

        // Fill area
        var fillArea = new GameObject("Fill Area", typeof(RectTransform));
        fillArea.transform.SetParent(go.transform, false);
        var faRT = fillArea.GetComponent<RectTransform>();
        faRT.anchorMin = Vector2.zero;
        faRT.anchorMax = Vector2.one;
        faRT.offsetMin = new Vector2(5, 0);
        faRT.offsetMax = new Vector2(-5, 0);

        var fill = new GameObject("Fill", typeof(RectTransform), typeof(CanvasRenderer), typeof(Image));
        fill.transform.SetParent(fillArea.transform, false);
        var fillRT = fill.GetComponent<RectTransform>();
        fillRT.anchorMin = Vector2.zero;
        fillRT.anchorMax = new Vector2(0, 1);
        fillRT.sizeDelta = Vector2.zero;
        fill.GetComponent<Image>().color = new Color(0.4f, 0.7f, 0.4f);

        // Handle slide area
        var handleArea = new GameObject("Handle Slide Area", typeof(RectTransform));
        handleArea.transform.SetParent(go.transform, false);
        var haRT = handleArea.GetComponent<RectTransform>();
        haRT.anchorMin = Vector2.zero;
        haRT.anchorMax = Vector2.one;
        haRT.offsetMin = new Vector2(10, 0);
        haRT.offsetMax = new Vector2(-10, 0);

        var handle = new GameObject("Handle", typeof(RectTransform), typeof(CanvasRenderer), typeof(Image));
        handle.transform.SetParent(handleArea.transform, false);
        var hRT = handle.GetComponent<RectTransform>();
        hRT.sizeDelta = new Vector2(20, 0);
        handle.GetComponent<Image>().color = Color.white;

        var slider = go.GetComponent<Slider>();
        slider.fillRect = fillRT;
        slider.handleRect = hRT;
        slider.minValue = min;
        slider.maxValue = max;
        slider.value = value;
        slider.targetGraphic = handle.GetComponent<Image>();

        return slider;
    }

    private Button CreateButton(Transform parent, string name, string label,
        Vector2 pos, Vector2 size, Color color)
    {
        var go = new GameObject(name, typeof(RectTransform), typeof(CanvasRenderer), typeof(Image), typeof(Button));
        go.transform.SetParent(parent, false);
        var rt = go.GetComponent<RectTransform>();
        rt.anchoredPosition = pos;
        rt.sizeDelta = size;
        go.GetComponent<Image>().color = color;

        var textGO = new GameObject("Text", typeof(RectTransform), typeof(CanvasRenderer), typeof(Text));
        textGO.transform.SetParent(go.transform, false);
        var trt = textGO.GetComponent<RectTransform>();
        trt.anchorMin = Vector2.zero;
        trt.anchorMax = Vector2.one;
        trt.sizeDelta = Vector2.zero;

        var t = textGO.GetComponent<Text>();
        t.text = label;
        t.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        t.fontSize = 14;
        t.color = Color.white;
        t.alignment = TextAnchor.MiddleCenter;

        return go.GetComponent<Button>();
    }

    private Toggle CreateToggle(Transform parent, string name, string label, Vector2 pos)
    {
        var go = new GameObject(name, typeof(RectTransform), typeof(Toggle));
        go.transform.SetParent(parent, false);
        var rt = go.GetComponent<RectTransform>();
        rt.anchoredPosition = pos;
        rt.sizeDelta = new Vector2(280, 25);

        // Checkbox background
        var bgGO = new GameObject("Background", typeof(RectTransform), typeof(CanvasRenderer), typeof(Image));
        bgGO.transform.SetParent(go.transform, false);
        var bgRT = bgGO.GetComponent<RectTransform>();
        bgRT.anchorMin = new Vector2(0, 0.5f);
        bgRT.anchorMax = new Vector2(0, 0.5f);
        bgRT.anchoredPosition = new Vector2(12, 0);
        bgRT.sizeDelta = new Vector2(20, 20);
        bgGO.GetComponent<Image>().color = new Color(0.3f, 0.3f, 0.3f);

        // Checkmark
        var checkGO = new GameObject("Checkmark", typeof(RectTransform), typeof(CanvasRenderer), typeof(Image));
        checkGO.transform.SetParent(bgGO.transform, false);
        var chkRT = checkGO.GetComponent<RectTransform>();
        chkRT.anchorMin = new Vector2(0.15f, 0.15f);
        chkRT.anchorMax = new Vector2(0.85f, 0.85f);
        chkRT.sizeDelta = Vector2.zero;
        checkGO.GetComponent<Image>().color = new Color(0.4f, 0.8f, 0.4f);

        // Label
        var labelGO = new GameObject("Label", typeof(RectTransform), typeof(CanvasRenderer), typeof(Text));
        labelGO.transform.SetParent(go.transform, false);
        var lRT = labelGO.GetComponent<RectTransform>();
        lRT.anchorMin = new Vector2(0, 0);
        lRT.anchorMax = new Vector2(1, 1);
        lRT.offsetMin = new Vector2(28, 0);
        lRT.offsetMax = Vector2.zero;

        var lt = labelGO.GetComponent<Text>();
        lt.text = label;
        lt.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        lt.fontSize = 14;
        lt.color = Color.white;
        lt.alignment = TextAnchor.MiddleLeft;

        var toggle = go.GetComponent<Toggle>();
        toggle.graphic = checkGO.GetComponent<Image>();
        toggle.targetGraphic = bgGO.GetComponent<Image>();
        toggle.isOn = false;

        return toggle;
    }

    private InputField CreateInputField(Transform parent, string name, string defaultValue,
        Vector2 pos, Vector2 size)
    {
        var go = new GameObject(name, typeof(RectTransform), typeof(CanvasRenderer), typeof(Image), typeof(InputField));
        go.transform.SetParent(parent, false);
        var rt = go.GetComponent<RectTransform>();
        rt.anchoredPosition = pos;
        rt.sizeDelta = size;
        go.GetComponent<Image>().color = new Color(0.25f, 0.25f, 0.25f);

        var textGO = new GameObject("Text", typeof(RectTransform), typeof(CanvasRenderer), typeof(Text));
        textGO.transform.SetParent(go.transform, false);
        var trt = textGO.GetComponent<RectTransform>();
        trt.anchorMin = Vector2.zero;
        trt.anchorMax = Vector2.one;
        trt.offsetMin = new Vector2(5, 2);
        trt.offsetMax = new Vector2(-5, -2);

        var t = textGO.GetComponent<Text>();
        t.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        t.fontSize = 14;
        t.color = Color.white;
        t.alignment = TextAnchor.MiddleCenter;
        t.supportRichText = false;

        var input = go.GetComponent<InputField>();
        input.textComponent = t;
        input.text = defaultValue;

        return input;
    }
}
