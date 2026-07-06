using UnityEngine;

/// <summary>
/// Free-fly camera controller for the crowd demo (legacy Input Manager).
///
/// Controls:
///   - Move:     W/A/S/D or arrow keys (relative to where the camera looks)
///   - Up/Down:  E / Q  (also Space / Left-Ctrl)
///   - Look:     hold the RIGHT mouse button and move the mouse
///               (left mouse is left free for the UI)
///   - Faster:   hold Left-Shift
///   - Speed:    mouse scroll wheel adjusts move speed
///   - Reset:    press R to return to the starting view
///
/// Attach to the Main Camera (MotionControlUI adds one automatically if missing).
/// Uses a clamped delta time so a focus-regain frame spike never teleports the camera.
/// </summary>
public class FreeCameraController : MonoBehaviour
{
    [Header("Movement")]
    // these speeds look large because the Paladin is modelled at a large
    // world-unit scale; smaller values would otherwise feel sluggish in this scene.
    [Tooltip("Base movement speed in world units per second.")]
    public float moveSpeed = 120f;
    [Tooltip("Multiplier applied while holding the fast key.")]
    public float fastMultiplier = 4f;
    public float minSpeed = 5f;
    public float maxSpeed = 500f;

    [Header("Look")]
    public float lookSensitivity = 1.2f;
    public bool invertY = false;
    [Tooltip("Require holding the right mouse button to rotate (keeps left click for UI).")]
    public bool requireRightMouseToLook = true;

    [Header("Keys")]
    public KeyCode upKey = KeyCode.E;
    public KeyCode downKey = KeyCode.Q;
    public KeyCode fastKey = KeyCode.LeftShift;
    public KeyCode resetKey = KeyCode.R;

    private float _yaw;
    private float _pitch;
    private Vector3 _startPos;
    private Quaternion _startRot;

    void Start()
    {
        CacheStartPose();
        Vector3 e = transform.eulerAngles;
        _yaw = e.y;
        _pitch = NormalizePitch(e.x);
    }

    /// <summary>
    /// Records the current transform as the "home" view returned to on Reset.
    /// Call after any external camera repositioning (e.g. MultiCharacterController reframe).
    /// </summary>
    public void CacheStartPose()
    {
        _startPos = transform.position;
        _startRot = transform.rotation;
    }

    void Update()
    {
        HandleLook();
        HandleMove();

        if (Input.GetKeyDown(resetKey))
        {
            transform.SetPositionAndRotation(_startPos, _startRot);
            Vector3 e = _startRot.eulerAngles;
            _yaw = e.y;
            _pitch = NormalizePitch(e.x);
        }
    }

    private void HandleLook()
    {
        if (requireRightMouseToLook && !Input.GetMouseButton(1))
            return;

        float mx = Input.GetAxis("Mouse X") * lookSensitivity;
        float my = Input.GetAxis("Mouse Y") * lookSensitivity * (invertY ? 1f : -1f);

        _yaw += mx;
        _pitch = Mathf.Clamp(_pitch + my, -89f, 89f);
        transform.rotation = Quaternion.Euler(_pitch, _yaw, 0f);
    }

    private void HandleMove()
    {
        // Adjust speed with the scroll wheel.
        float scroll = Input.GetAxis("Mouse ScrollWheel");
        if (Mathf.Abs(scroll) > 0.0001f)
            moveSpeed = Mathf.Clamp(moveSpeed * (1f + scroll * 2f), minSpeed, maxSpeed);

        float h = Input.GetAxis("Horizontal"); // A/D, <-/->
        float v = Input.GetAxis("Vertical");   // W/S, up/down
        float up = (Input.GetKey(upKey) || Input.GetKey(KeyCode.Space) ? 1f : 0f)
                 - (Input.GetKey(downKey) || Input.GetKey(KeyCode.LeftControl) ? 1f : 0f);

        Vector3 dir = transform.right * h + transform.forward * v + Vector3.up * up;
        if (dir.sqrMagnitude > 1f) dir.Normalize();

        float speed = moveSpeed * (Input.GetKey(fastKey) ? fastMultiplier : 1f);
        // Clamp dt so a focus-regain spike can't teleport the camera.
        float dt = Mathf.Min(Time.unscaledDeltaTime, 0.1f);
        transform.position += dir * speed * dt;
    }

    private static float NormalizePitch(float x) => (x > 180f) ? x - 360f : x;
}
