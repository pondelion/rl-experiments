using UnityEngine;

/// <summary>
/// Web のデモ用: ページから場面を変えられるようにし、左上に描画の速さ(fps)を出す。
/// ページからは SendMessage("Demo", "NextScene") で次の場面、SendMessage("Demo", "SetAutoInterval", "秒") で
/// その秒数ごとに自動で場面を変える(0 で止める)。場面の seed は 1,000 万以上の範囲から選び、学習(0 から)・
/// val(100 万から)・test(200 万から)のどれとも重ならないようにする。
/// SendMessage("Demo", "SetFreeCamera", "1") でカメラを自分で動かすモードにする("0" で戻す):
/// 左ドラッグで向き、WASD・矢印キーで前後左右、Q・E で下・上、Shift を押しながらで速く動く。
/// </summary>
public class GreenhouseDemo : MonoBehaviour
{
    public GreenhouseGenerator Generator;
    public const int SeedBase = 10_000_000;
    public float MoveSpeed = 1.5f;  // 移動の速さ [m/s]
    public float LookSpeed = 2f;    // マウスの動き 1 単位あたりの回転 [度]
    /// <summary>
    /// 場面の設定の候補(空なら生成器の P をそのまま使う)。場面ごとにこの中から 1 つを選ぶ。
    /// 段 2a のモデルのビルドで、学習中に方策が選んだ設定(ラウンドごと)を入れる(GreenhouseBuilder.BuildWebVariant)。
    /// </summary>
    public SceneParams[] ParamSets = new SceneParams[0];
    float autoInterval, nextAuto, fps;
    bool freeCamera;
    float yaw, pitch;
    System.Random rng = new System.Random();

    void Start()
    {
        NextScene();
    }

    /// <summary>新しい seed で場面とカメラ・天候・地面を作り直す。</summary>
    public void NextScene()
    {
        if (ParamSets.Length > 0) Generator.P = ParamSets[rng.Next(ParamSets.Length)];
        Generator.Seed = SeedBase + rng.Next(0, 1_000_000_000);
        Generator.Generate(Generator.Seed);
        Generator.RandomizeView(Generator.Seed);
        SyncAngles();
        nextAuto = Time.unscaledTime + autoInterval;
    }

    /// <summary>"1" でカメラを自分で動かすモード、"0" で戻す。</summary>
    public void SetFreeCamera(string on)
    {
        freeCamera = on == "1";
        SyncAngles();
    }

    // 今のカメラの向きを、マウスで足し引きする角度に写す
    void SyncAngles()
    {
        var e = Generator.TargetCamera.transform.eulerAngles;
        yaw = e.y;
        pitch = e.x > 180f ? e.x - 360f : e.x;
    }

    void MoveCamera()
    {
        var cam = Generator.TargetCamera.transform;
        if (Input.GetMouseButton(0))
        {
            yaw += Input.GetAxisRaw("Mouse X") * LookSpeed;
            pitch = Mathf.Clamp(pitch - Input.GetAxisRaw("Mouse Y") * LookSpeed, -85f, 85f);
        }
        cam.rotation = Quaternion.Euler(pitch, yaw, 0f);

        var move = Vector3.zero;
        if (Input.GetKey(KeyCode.W) || Input.GetKey(KeyCode.UpArrow)) move += cam.forward;
        if (Input.GetKey(KeyCode.S) || Input.GetKey(KeyCode.DownArrow)) move -= cam.forward;
        if (Input.GetKey(KeyCode.D) || Input.GetKey(KeyCode.RightArrow)) move += cam.right;
        if (Input.GetKey(KeyCode.A) || Input.GetKey(KeyCode.LeftArrow)) move -= cam.right;
        if (Input.GetKey(KeyCode.E)) move += Vector3.up;
        if (Input.GetKey(KeyCode.Q)) move -= Vector3.up;
        var fast = Input.GetKey(KeyCode.LeftShift) || Input.GetKey(KeyCode.RightShift);
        cam.position += move.normalized * MoveSpeed * (fast ? 3f : 1f) * Time.unscaledDeltaTime;
    }

    /// <summary>自動で場面を変える間隔(秒)。0 以下で止める。</summary>
    public void SetAutoInterval(string seconds)
    {
        autoInterval = float.TryParse(seconds, System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out var s) ? s : 0f;
        nextAuto = Time.unscaledTime + autoInterval;
    }

    void Update()
    {
        fps = Mathf.Lerp(fps, 1f / Mathf.Max(1e-4f, Time.unscaledDeltaTime), 0.05f);
        if (autoInterval > 0f && Time.unscaledTime >= nextAuto) NextScene();
        if (freeCamera) MoveCamera();
    }

    void OnGUI()
    {
        GUI.Label(new Rect(6, 4, 520, 20), $"{fps:F0} fps  seed {Generator.Seed}  scene v{Generator.SceneVersion}" +
                  (freeCamera ? "  (left drag: look  WASD: move  Q/E: down/up  Shift: fast)" : ""));
    }
}
