using System.Collections.Generic;
using System.IO;
using Unity.InferenceEngine;
using Unity.MLAgents;
using Unity.MLAgents.Policies;
using UnityEngine;

/// <summary>
/// 学習以外のとき(ブラウザのデモ、Unity の中だけでの評価)の画面と方策の切り替え。
///
/// 画面:
/// - 左半分: 一人称視点(エージェントの目の高さのカメラ)。エージェントには画像は入らず、見ているのは光線だけ
/// - 右半分: 迷路の真上からの図。エージェントが飛ばした 16 本の光線を、当たった物の色で描く
///   (白 壁、黄 鍵、橙 扉、緑 出口、灰 何にも当たらない)。今のエピソードで通った跡を青い線で描く
/// - 鍵・扉・出口の状態、迷路の番号、成功したエピソードの数、描画の速さ(fps)を出す
///
/// 方策の切り替え: ページの JS から SendMessage("Demo", "SetPolicy", "名前") で呼ぶ。
/// 名前は Models に入れたモデルの名前か "random"(判断ごとに一様にランダムな行動)か "human"(キーボードで人が操作する)。
/// 画面の中のボタンと数字キー(1, 2, ...)でも切り替えられる。
/// 迷路の大きさ: 画面の - / + ボタンかキーで 4 x 4 〜 14 x 14 に変えられる(最初は MazeAgent.DefaultSize = 6 x 6)。
///
/// Unity の中だけでの評価(バッチモードのビルドで使う):
///   -policy 名前 -evalEpisodes 回数 -evalLayout 最初の迷路の番号 [-evalSize 大きさ] -evalOut 結果の JSON のパス
/// を付けて起動すると、迷路の番号を 1 つずつ進めながら回し、成功したか・鍵・扉・かかったステップを JSON に書いて終わる。
///
/// 学習中(Python とつながっているとき)は、表示用のカメラと線をすべて止めて何もしない。
/// </summary>
public class MazeDemo : MonoBehaviour
{
    public MazeAgent Agent;
    public MazeRoom Room;

    /// <summary>表示用のカメラ。</summary>
    public Camera FirstPersonView, OverheadView;

    /// <summary>光線を描く線の材質(色は線ごとに変える)。</summary>
    public Material RayMaterial;

    /// <summary>
    /// 画面の中のボタンに出す、方策ごとの表示名と成績の短い説明(英語。Web 向けのビルドに日本語のフォントがないため)。
    /// 空なら ModelNames の名前だけを出す。
    /// </summary>
    public string[] ModelLabels = new string[0], ModelDetails = new string[0];

    /// <summary>切り替えて使える方策と、その名前(ページのボタンの名前と同じ)。</summary>
    public ModelAsset[] Models = new ModelAsset[0];
    public string[] ModelNames = new string[0];

    /// <summary>真上からの図にだけ映す物(光線)の層。一人称視点には映さない。</summary>
    public const int OverheadOnlyLayer = 30;

    /// <summary>一人称視点に映さない、エージェントの体の層。</summary>
    public const int AgentBodyLayer = 29;

    static readonly Color[] KindColors =
    {
        new Color(0.6f, 0.6f, 0.6f, 0.5f), // 何にも当たらない
        new Color(0.95f, 0.95f, 0.95f),    // 壁
        new Color(1f, 0.85f, 0.1f),        // 鍵
        new Color(1f, 0.5f, 0.15f),        // 扉
        new Color(0.2f, 0.9f, 0.4f),       // 出口
    };

    BehaviorParameters behavior;
    LineRenderer[] rayLines;
    LineRenderer trail;  // 今のエピソードで通った跡(真上からの図だけに描く)
    readonly List<Vector3> trailPoints = new List<Vector3>();
    string policyName = "";
    float smoothedFrameSeconds = 1f / 60f;
    int episodes, successes;

    // 評価
    int evalEpisodes, evalLayout, evalSize, episodeIndex = -1;
    string evalOut;
    readonly List<int> evalSuccess = new List<int>(), evalKey = new List<int>(), evalDoor = new List<int>(), evalSteps = new List<int>();
    readonly List<float> evalVisited = new List<float>();
    float evalStartTime;

    void Start()
    {
        behavior = Agent.GetComponent<BehaviorParameters>();

        if (Academy.Instance.IsCommunicatorOn)
        {
            FirstPersonView.enabled = OverheadView.enabled = false;
            enabled = false;
            return;
        }

        rayLines = new LineRenderer[Agent.RayCount];
        for (var i = 0; i < rayLines.Length; i++)
        {
            var line = new GameObject($"Ray{i}").AddComponent<LineRenderer>();
            line.gameObject.layer = OverheadOnlyLayer;
            line.positionCount = 2;
            line.startWidth = line.endWidth = 0.08f;
            line.sharedMaterial = RayMaterial;
            line.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            rayLines[i] = line;
        }
        trail = new GameObject("Trail").AddComponent<LineRenderer>();
        trail.gameObject.layer = OverheadOnlyLayer;
        trail.startWidth = trail.endWidth = 0.25f;
        trail.sharedMaterial = RayMaterial;
        trail.startColor = trail.endColor = new Color(0.3f, 0.6f, 1f, 0.6f);
        trail.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        trail.positionCount = 0;

        // 前のエピソードの結果を数える(画面の表示と評価)
        Agent.OverrideLayout = OnEpisodeBeginLayout;

        var args = System.Environment.GetCommandLineArgs();
        SetPolicy(GetArg(args, "-policy") ?? (ModelNames.Length > 0 ? ModelNames[0] : "human"));

        var screenshot = GetArg(args, "-screenshot");
        if (screenshot != null)
            StartCoroutine(CaptureAndQuit(screenshot, float.Parse(GetArg(args, "-screenshotAfter") ?? "8")));

        var n = GetArg(args, "-evalEpisodes");
        if (n != null)
        {
            evalEpisodes = int.Parse(n);
            evalLayout = int.Parse(GetArg(args, "-evalLayout") ?? "3000000");
            evalSize = int.Parse(GetArg(args, "-evalSize") ?? Agent.DefaultSize.ToString());
            Agent.DefaultSize = evalSize;
            evalOut = GetArg(args, "-evalOut");
            evalStartTime = Time.realtimeSinceStartup;
            // 速く回す(物理の 1 ステップの時間は変えないので、結果は等倍と同じ)
            Time.timeScale = 20f;
            Application.targetFrameRate = -1;
            QualitySettings.vSyncCount = 0;
            FirstPersonView.enabled = OverheadView.enabled = false;
        }
        else
        {
            // デモ: 打ち切りまでの時間を迷路の大きさに合わせる(評価は場面の値 80 秒のまま)
            Agent.MaxStep = TimeLimitSteps(Agent.DefaultSize);
        }
    }

    /// <summary>
    /// エピソードの始めに MazeAgent から呼ばれ、使う迷路の番号を返す。
    /// このときの Agent の状態は、まだ前のエピソードの結果のまま(最初の呼び出しは、まだ何も終わっていない)。
    /// </summary>
    int OnEpisodeBeginLayout()
    {
        if (episodeIndex >= 0)
        {
            episodes++;
            if (Agent.ReachedExit) successes++;
            if (evalOut != null)
            {
                evalSuccess.Add(Agent.ReachedExit ? 1 : 0);
                evalKey.Add(Agent.HasKey ? 1 : 0);
                evalDoor.Add(Agent.DoorOpened ? 1 : 0);
                evalSteps.Add(Agent.EpisodeSteps);
                evalVisited.Add(Agent.LastVisitedFraction);
                if (evalSuccess.Count >= evalEpisodes)
                {
                    WriteEvalResult();
                    Application.Quit();
                }
            }
        }
        episodeIndex++;
        trailPoints.Clear();
        // 評価: 番号を 1 つずつ進める。デモ: 学習・val・test に使っていない番号(3,000,000 〜)からランダムに選ぶ
        return evalOut != null ? evalLayout + episodeIndex : 3_000_000 + UnityEngine.Random.Range(0, 1_000_000);
    }

    /// <summary>デモで選べる迷路の大きさの範囲(部屋の数 / 1 辺)。</summary>
    public const int MinDemoSize = 4, MaxDemoSize = MazeRoom.MaxSize;

    /// <summary>
    /// デモの打ち切りまでの物理ステップの数。4 x 4 で 80 秒とし、部屋の数に比例して長くする
    /// (地図を知っている制御でも、8 x 8 で最長 79 秒かかったため)。
    /// </summary>
    static int TimeLimitSteps(int size) => 4000 * size * size / 16;

    /// <summary>迷路の大きさを変え、今のエピソードを打ち切って新しい迷路で始める。成功の数え直しもする。</summary>
    public void SetSize(int size)
    {
        size = Mathf.Clamp(size, MinDemoSize, MaxDemoSize);
        if (size == Agent.DefaultSize) return;
        Agent.DefaultSize = size;
        Agent.MaxStep = TimeLimitSteps(size);
        episodes = successes = 0;
        episodeIndex = -1;  // 打ち切ったエピソードは数えない
        Agent.EndEpisode();
    }

    /// <summary>方策を切り替える。ページの JS から SendMessage で呼ぶ。</summary>
    public void SetPolicy(string name)
    {
        // "oracle": 迷路の地図を知っている参照用の制御(評価の -policy oracle で使う。課題が解けることの確認用)
        Agent.UseOracle = name == "oracle";
        // "random": 判断ごとに一様にランダムな行動(学習した方策と見比べる用)
        Agent.UseRandom = name == "random";
        if (name == "human" || name == "oracle" || name == "random")
        {
            behavior.BehaviorType = BehaviorType.HeuristicOnly;
            policyName = name;
            return;
        }
        var index = System.Array.IndexOf(ModelNames, name);
        if (index < 0)
        {
            Debug.LogError($"[MazeDemo] unknown policy {name}");
            return;
        }
        // Python の評価と同じく、方策の確率どおりに行動を選ぶ(最も確率が高い行動だけだと、迷路では同じ所を回り続けやすい)
        behavior.DeterministicInference = false;
        // 先にモデルを渡す(モデルがないまま InferenceOnly にすると、ML-Agents が例外を出す)
        Agent.SetModel(behavior.BehaviorName, Models[index], InferenceDevice.Burst);
        behavior.BehaviorType = BehaviorType.InferenceOnly;
        policyName = name;
    }

    void WriteEvalResult()
    {
        var seconds = (Time.realtimeSinceStartup - evalStartTime).ToString("F1", System.Globalization.CultureInfo.InvariantCulture);
        var json = $"{{\"policy\":\"{policyName}\",\"layout\":{evalLayout},\"size\":{evalSize},\"episodes\":{evalSuccess.Count}," +
                   $"\"success\":[{string.Join(",", evalSuccess)}],\"key\":[{string.Join(",", evalKey)}]," +
                   $"\"door\":[{string.Join(",", evalDoor)}],\"steps\":[{string.Join(",", evalSteps)}]," +
                   $"\"visited\":[{string.Join(",", evalVisited.ConvertAll(v => v.ToString("F3", System.Globalization.CultureInfo.InvariantCulture)))}]," +
                   $"\"seconds\":{seconds}}}";
        File.WriteAllText(evalOut, json);
        Debug.Log($"[MazeDemo] eval written {evalOut}: {json}");
    }

    /// <summary>
    /// ページのサムネイル用に、画面(一人称視点・真上からの図)を 1 枚の JPEG に描いて保存し、終わる。
    /// -screenshot 保存先 [-screenshotAfter 秒] で使う。
    /// </summary>
    System.Collections.IEnumerator CaptureAndQuit(string path, float afterSeconds)
    {
        yield return new WaitForSeconds(afterSeconds);
        yield return new WaitForEndOfFrame();
        const int w = 1280, h = 720;
        var rt = RenderTexture.GetTemporary(w, h, 24);
        foreach (var c in new[] { FirstPersonView, OverheadView })
        {
            c.targetTexture = rt;
            c.Render();
            c.targetTexture = null;
        }
        RenderTexture.active = rt;
        var image = new Texture2D(w, h, TextureFormat.RGB24, false);
        image.ReadPixels(new Rect(0, 0, w, h), 0, 0);
        image.Apply();
        RenderTexture.active = null;
        RenderTexture.ReleaseTemporary(rt);
        File.WriteAllBytes(path, image.EncodeToJPG(85));
        Debug.Log($"[MazeDemo] screenshot written {path}");
        Application.Quit();
    }

    void LateUpdate()
    {
        smoothedFrameSeconds = Mathf.Lerp(smoothedFrameSeconds, Time.unscaledDeltaTime, 0.05f);
        if (evalOut != null) return;

        // 一人称視点のカメラを目の高さ(床から 1.4 m)に合わせる
        var t = Agent.transform;
        FirstPersonView.transform.SetPositionAndRotation(t.position + Vector3.up * 0.6f, t.rotation);

        // 真上からの図: 迷路の全体が右半分に収まるようにする
        var extent = Room.Size * Room.CellSize;
        var center = Room.transform.TransformPoint(new Vector3(extent / 2, 0, extent / 2));
        OverheadView.transform.SetPositionAndRotation(center + Vector3.up * 30f, Quaternion.Euler(90, 0, 0));
        var aspect = Mathf.Max(OverheadView.aspect, 1e-3f);
        OverheadView.orthographicSize = (extent / 2 + 0.5f) / Mathf.Min(1f, aspect);

        // 通った跡: 0.3 m 動くごとに点を足す(光線の下に描く)
        var here = new Vector3(t.position.x, 2.1f, t.position.z);
        if (trailPoints.Count == 0 || (trailPoints[trailPoints.Count - 1] - here).sqrMagnitude > 0.09f)
        {
            trailPoints.Add(here);
            trail.positionCount = trailPoints.Count;
            trail.SetPositions(trailPoints.ToArray());
        }

        // 光線(最後の判断のときの向き・長さ。床から少し上に描く)
        for (var i = 0; i < rayLines.Length; i++)
        {
            var direction = Quaternion.Euler(0, 360f * i / Agent.RayCount, 0) * t.forward;
            var from = new Vector3(t.position.x, 2.2f, t.position.z);
            rayLines[i].SetPosition(0, from);
            rayLines[i].SetPosition(1, from + direction * Agent.RayDistances[i]);
            rayLines[i].startColor = rayLines[i].endColor = KindColors[Agent.RayKinds[i]];
        }
    }

    void OnGUI()
    {
        if (evalOut != null) return;
        var w = Screen.width;
        var h = Screen.height;
        var style = new GUIStyle(GUI.skin.label) { fontSize = Mathf.Max(12, h / 40) };
        var shadow = new GUIStyle(style) { normal = { textColor = Color.black } };
        var line = style.fontSize * 1.6f;

        var status = $"key: {(Agent.HasKey ? "yes" : "no")}   door: {(Agent.DoorOpened ? "open" : "closed")}";
        var info = $"{(policyName == "human" ? "manual" : policyName == "random" ? "baseline" : "model")}: {DisplayName(policyName)}   " +
                   $"time: {Agent.StepCount * Time.fixedDeltaTime:F0}/{Agent.MaxStep * Time.fixedDeltaTime:F0}s   " +
                   $"render: {1f / Mathf.Max(smoothedFrameSeconds, 1e-4f):F0} fps";
        Label(new Rect(8, 6, w / 2f, line), "first-person view (the agent sees only the 16 rays)", style, shadow);
        Label(new Rect(8, 6 + line, w / 2f, line), info, style, shadow);
        Label(new Rect(8, 6 + 2 * line, w / 2f, line), status, style, shadow);
        Label(new Rect(w / 2f + 8, 6, w / 2f, line),
              $"top view   maze #{Room.LayoutId} ({Room.Size}x{Room.Size})   reached exit: {successes}/{episodes}", style, shadow);
        Label(new Rect(w / 2f + 8, 6 + line, w / 2f, line),
              "rays: white wall, yellow key, orange door, green exit", style, shadow);
        if (policyName == "human")
            Label(new Rect(8, h - line - 6, w / 2f, line), "W/S move, A/D turn", style, shadow);

        // 方策の切り替えのボタン(右半分の下。数字キー 1, 2, ... でも選べる)。
        // 「学習したモデル」と「手動」を分けて並べ、モデルのボタンには表示名と成績を 2 行で出す
        var names = PolicyChoices();
        var groupWidth = style.fontSize * 4.5f;
        var gap = 6f;
        var bw = Mathf.Max(60f, (w / 2f - 16 - 3 * groupWidth - gap * (names.Length + 3)) / Mathf.Max(names.Length, 1));
        var bh = style.fontSize * 2.9f;
        var y = h - bh - 8;
        var buttonStyle = new GUIStyle(GUI.skin.button) { fontSize = Mathf.Max(10, style.fontSize * 4 / 5) };
        var x = w / 2f + 8;
        if (ModelNames.Length > 0)
        {
            Label(new Rect(x, y + bh / 2 - style.fontSize, groupWidth, style.fontSize * 2), "Model:", style, shadow);
            x += groupWidth;
        }
        for (var i = 0; i < names.Length; i++)
        {
            if (names[i] == "human" || names[i] == "random")
            {
                x += gap * 2;
                Label(new Rect(x, y + bh / 2 - style.fontSize, groupWidth, style.fontSize * 2),
                      names[i] == "human" ? "Manual:" : "Baseline:", style, shadow);
                x += groupWidth;
            }
            var label = $"{(names[i] == policyName ? "> " : "")}{i + 1}  {DisplayName(names[i])}";
            var index = System.Array.IndexOf(ModelNames, names[i]);
            if (index >= 0 && index < ModelDetails.Length) label += "\n" + ModelDetails[index];
            if (GUI.Button(new Rect(x, y, bw, bh), label, buttonStyle))
                SetPolicy(names[i]);
            x += bw + gap;
        }

        // 迷路の大きさの切り替え(方策のボタンの上。- / + キーでも変えられる)
        var sy = y - line * 1.4f - 6;
        var sx = w / 2f + 8;
        Label(new Rect(sx, sy, groupWidth * 2, line * 1.4f), "Maze size:", style, shadow);
        sx += groupWidth * 2;
        var sb = line * 1.4f;
        if (GUI.Button(new Rect(sx, sy, sb, sb), "-", buttonStyle)) SetSize(Agent.DefaultSize - 1);
        Label(new Rect(sx + sb + 6, sy, groupWidth * 1.6f, sb), $"{Agent.DefaultSize}x{Agent.DefaultSize}", style, shadow);
        if (GUI.Button(new Rect(sx + sb + 12 + groupWidth * 1.6f, sy, sb, sb), "+", buttonStyle)) SetSize(Agent.DefaultSize + 1);
        Label(new Rect(sx + 2 * sb + 18 + groupWidth * 1.6f, sy, w / 2f, sb),
              $"({MinDemoSize}-{MaxDemoSize}, keys - / +)", style, shadow);
    }

    /// <summary>画面のボタン・数字キーで選べる方策(割り当てた方策の後に、ランダムな行動、人の操作)。</summary>
    string[] PolicyChoices()
    {
        var names = new List<string>(ModelNames);
        names.Add("random");
        names.Add("human");
        return names.ToArray();
    }

    /// <summary>画面に出す方策の名前(ModelLabels があればそれ、なければ ModelNames の名前)。</summary>
    string DisplayName(string name)
    {
        if (name == "human") return "keyboard";
        if (name == "random") return "random actions";
        var index = System.Array.IndexOf(ModelNames, name);
        return index >= 0 && index < ModelLabels.Length ? ModelLabels[index] : name;
    }

    void Update()
    {
        if (evalOut != null) return;
        // 数字キー 1, 2, ... で方策を切り替える(人の操作のキー W/A/S/D・矢印とは重ならない)
        var names = PolicyChoices();
        for (var i = 0; i < names.Length && i < 9; i++)
            if (Input.GetKeyDown(KeyCode.Alpha1 + i) && names[i] != policyName)
                SetPolicy(names[i]);
        // - / + キー(テンキーも)で迷路の大きさを変える
        if (Input.GetKeyDown(KeyCode.Minus) || Input.GetKeyDown(KeyCode.KeypadMinus)) SetSize(Agent.DefaultSize - 1);
        if (Input.GetKeyDown(KeyCode.Equals) || Input.GetKeyDown(KeyCode.Plus) || Input.GetKeyDown(KeyCode.KeypadPlus))
            SetSize(Agent.DefaultSize + 1);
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
