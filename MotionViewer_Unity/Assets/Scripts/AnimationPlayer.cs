using UnityEngine;

/// <summary>
/// Plays back decoded vertex animation frames at a configurable fps, accumulating
/// Time.deltaTime so playback speed stays independent of the render framerate.
///
/// Attach it to the same GameObject as MeshDeformer (it auto-finds the component if
/// you leave it unassigned), call SetFrames() with the decoded frames, then Play().
/// </summary>
public class AnimationPlayer : MonoBehaviour
{
    [Header("References")]
    [Tooltip("MeshDeformer component to apply frames to.")]
    public MeshDeformer meshDeformer;

    [Header("Playback Settings")]
    // 30 fps is the default because the training clips were sampled at 30 fps;
    // a higher fps just replays the same frames sooner instead of interpolating new ones.
    public float fps = 30f;
    public bool loop = true;

    [Header("State (read-only)")]
    [SerializeField] private bool _isPlaying;
    [SerializeField] private int _currentFrame;
    [SerializeField] private int _totalFrames;

    private Vector3[][] _frames;
    private float _elapsed;

    public bool IsPlaying => _isPlaying;
    public int CurrentFrame => _currentFrame;
    public int TotalFrames => _totalFrames;

    void Start()
    {
        if (meshDeformer == null)
            meshDeformer = GetComponent<MeshDeformer>();
    }

    void Update()
    {
        if (!_isPlaying || _frames == null || _totalFrames == 0) return;

        if (fps <= 0f)
        {
            // Uncapped: advance one animation frame per Unity frame
            _currentFrame++;
            if (_currentFrame >= _totalFrames)
            {
                if (loop) _currentFrame = 0;
                else { _currentFrame = _totalFrames - 1; _isPlaying = false; return; }
            }
            meshDeformer.ApplyFrame(_currentFrame);
            return;
        }

        _elapsed += Time.deltaTime;
        float frameDuration = 1f / fps;

        int steps = Mathf.FloorToInt(_elapsed / frameDuration);
        if (steps == 0) return;
        _elapsed -= steps * frameDuration;

        // After a slow Unity frame several animation frames may be due. Only the last
        // one is ever seen, so go straight to it.
        _currentFrame += steps;
        if (_currentFrame >= _totalFrames)
        {
            if (loop)
            {
                _currentFrame %= _totalFrames;
            }
            else
            {
                _currentFrame = _totalFrames - 1;
                _isPlaying = false;
            }
        }
        meshDeformer.ApplyFrame(_currentFrame);
    }

    /// <summary>
    /// Loads decoded frames for playback. Also passes them to MeshDeformer.
    /// </summary>
    public void SetFrames(Vector3[][] frames)
    {
        _frames = frames;
        _totalFrames = frames.Length;
        _currentFrame = 0;
        _elapsed = 0f;
        _isPlaying = false;

        meshDeformer.Initialize();
        meshDeformer.SetFrames(frames);
        meshDeformer.ApplyFrame(0);

        Debug.Log($"[AnimationPlayer] Loaded {_totalFrames} frames, fps={fps}");
    }

    public void Play()
    {
        if (_frames == null || _totalFrames == 0) return;
        _isPlaying = true;
        _elapsed = 0f;
        Debug.Log($"[AnimationPlayer] Play (frame {_currentFrame}/{_totalFrames})");
    }

    public void Pause()
    {
        _isPlaying = false;
        Debug.Log($"[AnimationPlayer] Paused at frame {_currentFrame}");
    }

    public void Stop()
    {
        _isPlaying = false;
        _currentFrame = 0;
        _elapsed = 0f;
        if (_frames != null)
            meshDeformer.ApplyFrame(0);
        Debug.Log("[AnimationPlayer] Stopped");
    }

    /// <summary>
    /// Jump to a specific frame (for scrubbing).
    /// </summary>
    public void SetFrame(int frame)
    {
        if (_frames == null) return;
        _currentFrame = Mathf.Clamp(frame, 0, _totalFrames - 1);
        _elapsed = 0f;
        meshDeformer.ApplyFrame(_currentFrame);
    }
}
