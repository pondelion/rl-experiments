using System.Collections.Generic;
using System.IO;
using Unity.InferenceEngine;
using Unity.MLAgents;
using Unity.MLAgents.Policies;
using UnityEngine;

/// <summary>
/// 学習以外のとき(ブラウザのデモ、Unity の中だけでの評価)の画面と方策の切り替え。
///
/// 画面(マルチビュー):
/// - 左半分: 一人称視点(エージェントの目と同じ位置・向きのカメラを大きな解像度で描く)。
///   左下に、エージェントが実際に見ている 84 x 84 の画像を拡大して重ねる
/// - 右半分: 部屋の全体を斜め上から見下ろすカメラ。右上に真上からの小さな地図(ミニマップ)
/// - 撃った弾の線、当てた数・撃った数・使っている方策の名前を表示する
///
/// 方策の切り替え: ページの JS から SendMessage("Demo", "SetPolicy", "名前") で呼ぶ。
/// 名前は Models に入れたモデルの名前か "human"(キーボードで人が操作する)。
/// 画面の中のボタンと数字キー(1, 2, ...)でも切り替えられる。
///
/// Unity の中だけでの評価(バッチモードの Windows のビルドで使う):
///   -policy 名前 -evalEpisodes 回数 -evalSeed 種 -evalOut 結果の JSON のパス
/// を付けて起動すると、エピソードごとに乱数の種を (種 + 何回目) に決めて回し、当てた数を JSON に書いて終わる。
///
/// 学習中(Python とつながっているとき)は、表示用のカメラをすべて止めて何もしない。
/// </summary>
public class FpsDemo : MonoBehaviour
{
    public FpsAgent Agent;
    public FpsRoom Room;

    /// <summary>表示用のカメラ。</summary>
    public Camera FirstPersonView, OverheadView, MinimapView, ObservationPreview;

    /// <summary>ミニマップにだけ映す目印(自分・視野・的)。</summary>
    public Transform AgentMarker;
    public Transform[] TargetMarkers;

    /// <summary>撃った弾の線。</summary>
    public LineRenderer ShotLine;

    /// <summary>
    /// 方策ごとの、カメラの画像を重ねる枚数(exp00003 のフレームの重ね合わせ)。空なら全部 1 枚。
    /// LSTM の記憶は ML-Agents が方策の ONNX の memory_size を見て自動で持つので、ここでは要らない。
    /// </summary>
    public int[] ModelFrameStacks = new int[0];

    /// <summary>
    /// 画面の中のボタンに出す、方策ごとの表示名と成績の短い説明(英語。Web 向けのビルドに日本語のフォントがないため)。
    /// 空なら ModelNames の名前だけを出す。
    /// </summary>
    public string[] ModelLabels = new string[0], ModelDetails = new string[0];

    /// <summary>切り替えて使える方策と、その名前(ページのボタンの名前と同じ)。</summary>
    public ModelAsset[] Models;
    public string[] ModelNames;

    /// <summary>ミニマップなどの目印を置く層。エージェントの目のカメラには映さない。</summary>
    public const int MarkerLayer = 31;

    BehaviorParameters behavior;
    RenderTexture previewTexture;
    string policyName = "";
    float smoothedFrameSeconds = 1f / 60f;

    // 評価
    int evalEpisodes, evalSeed, episodeIndex = -1;
    string evalOut;
    readonly List<int> evalHits = new List<int>();
    readonly List<int> evalShots = new List<int>();
    float evalStartTime;

    void Start()
    {
        behavior = Agent.GetComponent<BehaviorParameters>();

        if (Academy.Instance.IsCommunicatorOn)
        {
            // 学習中: 観測の画像は CameraSensor が目のカメラで描くので、表示用のカメラは要らない
            foreach (var c in new[] { FirstPersonView, OverheadView, MinimapView, ObservationPreview }) c.enabled = false;
            ShotLine.enabled = false;
            enabled = false;
            return;
        }

        previewTexture = new RenderTexture(84, 84, 16) { filterMode = FilterMode.Point };
        ObservationPreview.targetTexture = previewTexture;

        var args = System.Environment.GetCommandLineArgs();
        SetPolicy(GetArg(args, "-policy") ?? (ModelNames.Length > 0 ? ModelNames[0] : "human"));

        var screenshot = GetArg(args, "-screenshot");
        if (screenshot != null)
            StartCoroutine(CaptureAndQuit(screenshot, float.Parse(GetArg(args, "-screenshotAfter") ?? "8")));

        var episodes = GetArg(args, "-evalEpisodes");
        if (episodes != null)
        {
            evalEpisodes = int.Parse(episodes);
            evalSeed = int.Parse(GetArg(args, "-evalSeed") ?? "0");
            evalOut = GetArg(args, "-evalOut");
            evalStartTime = Time.realtimeSinceStartup;
            Agent.BeforeEpisodeBegin = OnEvalEpisodeBegin;
            // 速く回す(物理の 1 ステップの時間は変えないので、結果は等倍と同じ)
            Time.timeScale = 20f;
            Application.targetFrameRate = -1;
            QualitySettings.vSyncCount = 0;
            foreach (var c in new[] { FirstPersonView, OverheadView, MinimapView, ObservationPreview }) c.enabled = false;
        }
    }

    /// <summary>方策を切り替える。ページの JS から SendMessage で呼ぶ。</summary>
    public void SetPolicy(string name)
    {
        if (name == "human")
        {
            behavior.BehaviorType = BehaviorType.HeuristicOnly;
            policyName = name;
            return;
        }
        var index = System.Array.IndexOf(ModelNames, name);
        if (index < 0)
        {
            Debug.LogError($"[FpsDemo] unknown policy {name}");
            return;
        }
        // 重ねる枚数が変わるときは、Agent を一度止めてセンサーを作り直す(止めるとエピソードも始めからになる)
        var stacks = index < ModelFrameStacks.Length ? ModelFrameStacks[index] : 1;
        var sensor = Agent.GetComponent<Unity.MLAgents.Sensors.CameraSensorComponent>();
        if (sensor.ObservationStacks != stacks)
        {
            // 作り直すときに前の方策(入力の形が違う)を読み込まないよう、いったん人の操作にしておく
            behavior.BehaviorType = BehaviorType.HeuristicOnly;
            Agent.enabled = false;
            sensor.ObservationStacks = stacks;
            Agent.enabled = true;
        }
        behavior.DeterministicInference = true; // 評価と同じく、確率が最も高い行動を選ぶ
        // 先にモデルを渡す(モデルがないまま InferenceOnly にすると、ML-Agents が例外を出す)
        Agent.SetModel(behavior.BehaviorName, Models[index], InferenceDevice.Burst);
        behavior.BehaviorType = BehaviorType.InferenceOnly;
        policyName = name;
    }

    /// <summary>
    /// ページのサムネイル用に、画面(一人称視点・俯瞰・ミニマップ・84 x 84 の画像)を 1 枚の JPEG に描いて保存し、終わる。
    /// 窓のないバッチモードでも撮れるよう、画面ではなく画像(RenderTexture)にカメラを描く。
    /// -screenshot 保存先 [-screenshotAfter 秒] で使う。
    /// </summary>
    System.Collections.IEnumerator CaptureAndQuit(string path, float afterSeconds)
    {
        yield return new WaitForSeconds(afterSeconds);
        yield return new WaitForEndOfFrame();

        const int w = 1280, h = 720;
        var rt = RenderTexture.GetTemporary(w, h, 24);
        // 画面と同じ並び。ミニマップは右上の正方形(高さの 36%)
        var minimapWidth = 0.36f * h / w;
        MinimapView.rect = new Rect(1 - minimapWidth - 0.01f, 1 - 0.36f - 0.01f, minimapWidth, 0.36f);
        foreach (var c in new[] { FirstPersonView, OverheadView, MinimapView })
        {
            c.targetTexture = rt;
            c.Render();
            c.targetTexture = null;
        }

        // 84 x 84 の画像を左下に重ねる(画面の表示と同じ位置・大きさ)
        RenderTexture.active = rt;
        GL.PushMatrix();
        GL.LoadPixelMatrix(0, w, h, 0);
        var size = Mathf.Min(w, h) * 0.28f;
        Graphics.DrawTexture(new Rect(8, h - size - 8, size, size), previewTexture);
        GL.PopMatrix();

        var image = new Texture2D(w, h, TextureFormat.RGB24, false);
        image.ReadPixels(new Rect(0, 0, w, h), 0, 0);
        image.Apply();
        RenderTexture.active = null;
        RenderTexture.ReleaseTemporary(rt);
        File.WriteAllBytes(path, image.EncodeToJPG(85));
        Debug.Log($"[FpsDemo] screenshot written {path}");
        Application.Quit();
    }

    void OnEvalEpisodeBegin()
    {
        // 前のエピソードの結果を記録する(最初の呼び出しは、まだ何も終わっていない)
        if (episodeIndex >= 0)
        {
            evalHits.Add(Agent.Hits);
            evalShots.Add(Agent.Shots);
            if (evalHits.Count >= evalEpisodes)
            {
                WriteEvalResult();
                Application.Quit();
                return;
            }
        }
        episodeIndex++;
        UnityEngine.Random.InitState(evalSeed + episodeIndex);
    }

    void WriteEvalResult()
    {
        var hits = string.Join(",", evalHits);
        var shots = string.Join(",", evalShots);
        var seconds = (Time.realtimeSinceStartup - evalStartTime).ToString("F1", System.Globalization.CultureInfo.InvariantCulture);
        var json = $"{{\"policy\":\"{policyName}\",\"seed\":{evalSeed},\"episodes\":{evalHits.Count}," +
                   $"\"hits\":[{hits}],\"shots\":[{shots}],\"seconds\":{seconds}}}";
        File.WriteAllText(evalOut, json);
        Debug.Log($"[FpsDemo] eval written {evalOut}: {json}");
    }

    void LateUpdate()
    {
        // 画面の描画の速さ(1 秒あたりのフレーム数)の表示用。1 フレームの時間をならして、数字のちらつきを抑える
        smoothedFrameSeconds = Mathf.Lerp(smoothedFrameSeconds, Time.unscaledDeltaTime, 0.05f);

        // 一人称視点・84 x 84 の画像のカメラを、目のカメラに合わせる
        var eye = Agent.EyeCamera.transform;
        foreach (var c in new[] { FirstPersonView, ObservationPreview })
            c.transform.SetPositionAndRotation(eye.position, eye.rotation);

        // ミニマップの目印を、自分と的の真上に置く
        AgentMarker.SetPositionAndRotation(
            new Vector3(Agent.transform.position.x, 5f, Agent.transform.position.z),
            Quaternion.Euler(0, Agent.transform.eulerAngles.y, 0));
        for (var i = 0; i < TargetMarkers.Length; i++)
        {
            var t = Room.Targets[i].transform.position;
            TargetMarkers[i].position = new Vector3(t.x, 5.1f, t.z);
        }

        // 撃った弾の線を少しの間だけ出す(当たりは黄色、外れは白)
        var showShot = Agent.LastShotTime >= 0 && Time.time - Agent.LastShotTime < 0.12f;
        ShotLine.enabled = showShot;
        if (showShot)
        {
            // 目の位置からだと一人称視点では点になるので、少し下から出す
            ShotLine.SetPosition(0, Agent.LastShotFrom + Vector3.down * 0.25f + Agent.transform.right * 0.2f);
            ShotLine.SetPosition(1, Agent.LastShotTo);
            var color = Agent.LastShotHit ? Color.yellow : Color.white;
            ShotLine.startColor = ShotLine.endColor = color;
        }
    }

    void OnGUI()
    {
        if (evalOut != null) return;
        var w = Screen.width;
        var h = Screen.height;
        var style = new GUIStyle(GUI.skin.label) { fontSize = Mathf.Max(12, h / 40) };
        var shadow = new GUIStyle(style) { normal = { textColor = Color.black } };

        // 84 x 84 の画像を左下に拡大して出す
        var size = Mathf.Min(w, h) * 0.28f;
        var rect = new Rect(8, h - size - 8, size, size);
        GUI.DrawTexture(rect, previewTexture);
        Label(new Rect(rect.x, rect.y - style.fontSize * 1.6f, w / 2f, style.fontSize * 1.6f),
              "agent input 84x84", style, shadow);

        // 照準の印(画面の中心)
        var cx = w / 4f;
        var cy = h / 2f;
        Label(new Rect(cx - 10, cy - style.fontSize * 0.8f, 20, style.fontSize * 1.6f), "+", style, shadow);

        var info = $"{(policyName == "human" ? "manual" : "model")}: {DisplayName(policyName)}   hits: {Agent.Hits}   shots: {Agent.Shots}   " +
                   $"time: {Agent.StepCount * Time.fixedDeltaTime:F0}/{Agent.MaxStep * Time.fixedDeltaTime:F0}s   " +
                   $"render: {1f / Mathf.Max(smoothedFrameSeconds, 1e-4f):F0} fps";
        Label(new Rect(8, 6, w / 2f, style.fontSize * 1.6f), "first-person view", style, shadow);
        Label(new Rect(8, 6 + style.fontSize * 1.6f, w, style.fontSize * 1.6f), info, style, shadow);
        Label(new Rect(w / 2f + 8, 6, w / 2f, style.fontSize * 1.6f), "overhead view", style, shadow);
        if (policyName == "human")
            Label(new Rect(w / 2f + 8, h - style.fontSize * 2f, w / 2f, style.fontSize * 1.6f),
                  "W/S/A/D move, arrows turn (Shift: fast), Space shoot", style, shadow);

        // 方策の切り替えのボタン(右半分の下。数字キー 1, 2, ... でも選べる)。
        // 「学習したモデル」と「手動」を分けて並べ、モデルのボタンには表示名と成績を 2 行で出す
        var names = PolicyChoices();
        var groupWidth = style.fontSize * 4.5f;
        var gap = 6f;
        var bw = Mathf.Max(60f, (w / 2f - 16 - 2 * groupWidth - gap * (names.Length + 1)) / Mathf.Max(names.Length, 1));
        var bh = style.fontSize * 2.9f;
        var y = h - style.fontSize * 2.4f - bh - 6;
        var buttonStyle = new GUIStyle(GUI.skin.button) { fontSize = Mathf.Max(10, style.fontSize * 4 / 5) };
        var x = w / 2f + 8;
        Label(new Rect(x, y + bh / 2 - style.fontSize, groupWidth, style.fontSize * 2), "Model:", style, shadow);
        x += groupWidth;
        for (var i = 0; i < names.Length; i++)
        {
            if (names[i] == "human")
            {
                x += gap * 2;
                Label(new Rect(x, y + bh / 2 - style.fontSize, groupWidth, style.fontSize * 2), "Manual:", style, shadow);
                x += groupWidth;
            }
            var label = $"{(names[i] == policyName ? "> " : "")}{i + 1}  {DisplayName(names[i])}";
            var index = System.Array.IndexOf(ModelNames, names[i]);
            if (index >= 0 && index < ModelDetails.Length) label += "\n" + ModelDetails[index];
            if (GUI.Button(new Rect(x, y, bw, bh), label, buttonStyle))
                SetPolicy(names[i]);
            x += bw + gap;
        }
    }

    /// <summary>画面のボタン・数字キーで選べる方策(割り当てた方策の後に、人の操作)。</summary>
    string[] PolicyChoices()
    {
        var names = new List<string>(ModelNames);
        names.Add("human");
        return names.ToArray();
    }

    /// <summary>画面に出す方策の名前(ModelLabels があればそれ、なければ ModelNames の名前)。</summary>
    string DisplayName(string name)
    {
        if (name == "human") return "keyboard";
        var index = System.Array.IndexOf(ModelNames, name);
        return index >= 0 && index < ModelLabels.Length ? ModelLabels[index] : name;
    }

    void Update()
    {
        if (evalOut != null) return;
        // 数字キー 1, 2, ... で方策を切り替える(人の操作のキー W/A/S/D・矢印・Space とは重ならない)
        var names = PolicyChoices();
        for (var i = 0; i < names.Length && i < 9; i++)
            if (Input.GetKeyDown(KeyCode.Alpha1 + i) && names[i] != policyName)
                SetPolicy(names[i]);
    }

    static void Label(Rect rect, string text, GUIStyle style, GUIStyle shadow)
    {
        GUI.Label(new Rect(rect.x + 1, rect.y + 1, rect.width, rect.height), text, shadow);
        GUI.Label(rect, text, style);
    }

    static string GetArg(string[] args, string name)
    {
        var i = System.Array.IndexOf(args, name);
        return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
    }
}
