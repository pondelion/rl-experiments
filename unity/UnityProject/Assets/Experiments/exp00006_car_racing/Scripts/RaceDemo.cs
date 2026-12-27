using System.Collections;
using System.Collections.Generic;
using System.IO;
using Unity.InferenceEngine;
using Unity.MLAgents.Policies;
using UnityEngine;

/// <summary>
/// デモ(ブラウザ・Windows)と、Unity の中だけでの評価。学習のとき(RaceTraining が働くとき)は何もしない。
///
/// 画面: 車を後ろから追うカメラ。右上に真上から見たコース全体、カメラの方策のときは左下に方策が見ている前方の画像(84 × 84)を重ねる。
///   距離センサーの車には 13 本の光線を描く。左上に方策・コース・周回の時間・描画の速さ(fps)、下に切り替えのボタン。
/// 方策: 学習したモデル(名前が "ray_" で始まるものは距離センサーの車、"camera_" はカメラの車)、ランダムな行動、人の操作(矢印キー・WASD)。
/// コース: test のコース(番号 2,000,000〜)を順に。ボタンで前・次・新しいランダムなコース・やり直し。
/// 評価(-policy 名前 -evalStart 最初の番号 -evalCount 数 -evalOut JSON): 番号の続くコースをスタートの位置から 1 回ずつ走らせ、
///   1 周したか・ぶつかったか・時間を JSON に書いて終わる。
/// </summary>
public class RaceDemo : MonoBehaviour
{
    public const int TestStart = 2_000_000, TestCount = 100;

    public RaceTrack Track;
    public CarAgent RayCar, CameraCar;
    public Camera Follow, Overview, AgentView;
    public Material RayMaterial;

    public ModelAsset[] Models = new ModelAsset[0];
    public string[] ModelNames = new string[0];
    public string[] ModelLabels = new string[0];

    string policyName = "random";
    CarAgent car;
    int trackSeed = TestStart;
    int episodes, laps, crashes;
    float lastLap = -1f, bestLap = -1f;
    string lastResult = "";
    float smoothedFrameSeconds = 1f / 60f;
    LineRenderer[] rayLines;

    string evalOut;
    int evalCount;
    readonly List<int> evalLapped = new List<int>(), evalCrashed = new List<int>();
    readonly List<float> evalTimes = new List<float>();

    void Start()
    {
        if (CarAgent.ManualPhysics) return;  // 学習中
        foreach (var c in new[] { RayCar, CameraCar })
        {
            c.FallbackTrack = () => (trackSeed, "start");
            c.HeuristicAction = HeuristicAction;
            c.EpisodeFinished += OnEpisodeFinished;
        }
        rayLines = new LineRenderer[CarAgent.Rays];
        for (var i = 0; i < rayLines.Length; i++)
        {
            var line = new GameObject($"Ray{i}").AddComponent<LineRenderer>();
            line.transform.SetParent(transform, false);
            line.sharedMaterial = RayMaterial;
            line.widthMultiplier = 0.08f;
            line.positionCount = 2;
            rayLines[i] = line;
        }

        var args = System.Environment.GetCommandLineArgs();
        var screenshot = GetArg(args, "-screenshot");
        trackSeed = int.Parse(GetArg(args, "-track") ?? TestStart.ToString());  // 始めのコース(サムネイルを撮るコースを選ぶ用)
        evalOut = GetArg(args, "-evalOut");
        if (evalOut != null)
        {
            trackSeed = int.Parse(GetArg(args, "-evalStart") ?? TestStart.ToString());
            evalCount = int.Parse(GetArg(args, "-evalCount") ?? TestCount.ToString());
            Time.timeScale = 20f;
            Application.targetFrameRate = -1;
            QualitySettings.vSyncCount = 0;
        }
        SetPolicy(GetArg(args, "-policy") ?? (ModelNames.Length > 0 ? ModelNames[0] : "random"));
        if (screenshot != null)
            StartCoroutine(CaptureAndQuit(screenshot, float.Parse(GetArg(args, "-screenshotAfter") ?? "8")));
    }

    /// <summary>方策を切り替える。ページの JS から SendMessage で呼ぶ。</summary>
    public void SetPolicy(string name)
    {
        var index = System.Array.IndexOf(ModelNames, name);
        if (index < 0 && name != "human" && name != "random") name = "random";
        var useCamera = index >= 0 && name.StartsWith("camera_");
        var next = useCamera ? CameraCar : RayCar;
        // 使わない方の車は必ず止める(コースの上に残ると、ぶつかったり光線に映ったりする)
        (useCamera ? RayCar : CameraCar).gameObject.SetActive(false);
        next.gameObject.SetActive(true);
        car = next;
        var behavior = car.GetComponent<BehaviorParameters>();
        if (index >= 0)
        {
            // モデルを先に入れる(モデルのないまま InferenceOnly にすると ML-Agents が例外を出す)
            car.SetModel(behavior.BehaviorName, Models[index]);
            behavior.BehaviorType = BehaviorType.InferenceOnly;
        }
        else
        {
            behavior.BehaviorType = BehaviorType.HeuristicOnly;
        }
        policyName = name;
        if (AgentView != null)
        {
            if (AgentView.targetTexture == null)
                AgentView.targetTexture = new RenderTexture(84, 84, 16) { filterMode = FilterMode.Point };
            AgentView.enabled = useCamera;
        }
        // 起動の直後は、ML-Agents が最初の 1 歩で全エピソードを始めるので、ここでは始め直さない
        // (始め直すと、最初のエピソードが 0.02 秒で終わったものとして数えられ、コースの番号が 1 つずれる)
        if (started) Restart();
        started = true;
    }

    bool started;

    void Restart()
    {
        lastResult = "";
        car.EndEpisodeWithoutCounting();
    }

    void SelectTrack(int seed)
    {
        trackSeed = seed;
        Restart();
    }

    Vector2 HeuristicAction()
    {
        if (policyName == "random") return new Vector2(UnityEngine.Random.Range(-1f, 1f), UnityEngine.Random.Range(-1f, 1f));
        var steer = (Input.GetKey(KeyCode.RightArrow) || Input.GetKey(KeyCode.D) ? 1f : 0f)
                    - (Input.GetKey(KeyCode.LeftArrow) || Input.GetKey(KeyCode.A) ? 1f : 0f);
        var throttle = (Input.GetKey(KeyCode.UpArrow) || Input.GetKey(KeyCode.W) ? 1f : 0f)
                       - (Input.GetKey(KeyCode.DownArrow) || Input.GetKey(KeyCode.S) ? 1f : 0f);
        return new Vector2(steer, throttle);
    }

    void OnEpisodeFinished(bool lapped, bool crashed, float seconds)
    {
        if (car == null || !car.CountEpisode) return;
        if (evalOut != null)
        {
            if (evalLapped.Count >= evalCount) return;  // 書き出した後、終わるまでの間に走り終えた分は数えない
            evalLapped.Add(lapped ? 1 : 0);
            evalCrashed.Add(crashed ? 1 : 0);
            evalTimes.Add(seconds);
            if (evalLapped.Count >= evalCount) WriteEvalAndQuit();
            else trackSeed++;
            return;
        }
        episodes++;
        if (lapped)
        {
            laps++;
            lastLap = seconds;
            if (bestLap < 0 || seconds < bestLap) bestLap = seconds;
            lastResult = $"lap {seconds:F1} s";
        }
        else if (crashed)
        {
            crashes++;
            lastResult = $"crashed at {seconds:F1} s";
        }
        else lastResult = "time up";
    }

    void WriteEvalAndQuit()
    {
        var json = "{\"policy\": \"" + policyName + "\", \"lapped\": [" + string.Join(",", evalLapped) +
                   "], \"crashed\": [" + string.Join(",", evalCrashed) + "], \"seconds\": [" +
                   string.Join(",", evalTimes.ConvertAll(t => t.ToString("F2", System.Globalization.CultureInfo.InvariantCulture))) + "]}";
        File.WriteAllText(evalOut, json);
        Debug.Log($"[RaceDemo] eval written {evalOut}");
        Application.Quit();
    }

    void Update()
    {
        if (CarAgent.ManualPhysics || car == null) return;
        smoothedFrameSeconds = Mathf.Lerp(smoothedFrameSeconds, Time.unscaledDeltaTime, 0.05f);
        if (Input.GetKeyDown(KeyCode.N)) SelectTrack(trackSeed + 1);
        if (Input.GetKeyDown(KeyCode.P)) SelectTrack(trackSeed - 1);
        if (Input.GetKeyDown(KeyCode.R)) Restart();
    }

    void LateUpdate()
    {
        if (CarAgent.ManualPhysics || car == null) return;
        var t = car.transform;
        var target = t.position - t.forward * 9f + Vector3.up * 4.5f;
        Follow.transform.position = Vector3.Lerp(Follow.transform.position, target, 1f - Mathf.Exp(-6f * Time.deltaTime));
        Follow.transform.LookAt(t.position + t.forward * 6f + Vector3.up * 1f);

        var showRays = car == RayCar;
        if (showRays) car.UpdateRays();
        for (var i = 0; i < rayLines.Length; i++)
        {
            rayLines[i].enabled = showRays;
            if (!showRays) continue;
            var origin = new Vector3(t.position.x, Track.transform.position.y + CarAgent.RayHeight, t.position.z);
            var dir = Quaternion.AngleAxis(-90f + 15f * i, Vector3.up) * t.forward;
            rayLines[i].SetPosition(0, origin);
            rayLines[i].SetPosition(1, origin + dir * car.RayDistances[i]);
        }
    }

    void OnGUI()
    {
        if (CarAgent.ManualPhysics || car == null || evalOut != null) return;
        var w = Screen.width;
        var h = Screen.height;
        var style = new GUIStyle(GUI.skin.label) { fontSize = Mathf.Max(12, h / 40) };
        var shadow = new GUIStyle(style);
        shadow.normal.textColor = Color.black;
        var line = style.fontSize * 1.5f;
        var kind = System.Array.IndexOf(ModelNames, policyName) >= 0 ? "policy" : "baseline";
        Label(new Rect(8, 6, w, line), $"{kind}: {DisplayName(policyName)}   render: {1f / Mathf.Max(smoothedFrameSeconds, 1e-4f):F0} fps", style, shadow);
        var trackLabel = trackSeed >= TestStart && trackSeed < TestStart + TestCount
            ? $"test track {trackSeed - TestStart + 1}/{TestCount}" : $"random track #{trackSeed}";
        Label(new Rect(8, 6 + line, w, line), $"{trackLabel}   time {car.Elapsed:F1} s   speed {car.Speed * 3.6f:F0} km/h   " +
              $"progress {Mathf.Clamp01(car.Progress / Mathf.Max(Track.Length, 1f)) * 100f:F0}%", style, shadow);
        Label(new Rect(8, 6 + 2 * line, w, line), $"laps {laps}/{episodes}   crashes {crashes}   best lap " +
              (bestLap < 0 ? "-" : $"{bestLap:F1} s") + (lastResult != "" ? $"   last: {lastResult}" : ""), style, shadow);

        if (AgentView != null && AgentView.enabled && AgentView.targetTexture != null)
        {
            // 方策が見ている前方の画像(84 × 84 をそのまま拡大)
            var size = Mathf.Min(w, h) * 0.28f;
            GUI.DrawTexture(new Rect(8, h - bhOf(style) * 2.6f - size - 8, size, size), AgentView.targetTexture);
        }

        var buttonStyle = new GUIStyle(GUI.skin.button) { fontSize = Mathf.Max(10, style.fontSize * 4 / 5) };
        var bh = style.fontSize * 2f;
        var names = new List<string>(ModelNames) { "random", "human" };
        var bw = Mathf.Min(w / (names.Count + 1f), style.fontSize * 9f);
        var y = h - bh * 2.4f;
        for (var i = 0; i < names.Count; i++)
        {
            var label = (names[i] == policyName ? "> " : "") + DisplayName(names[i]);
            if (GUI.Button(new Rect(8 + i * (bw + 4), y, bw, bh), label, buttonStyle)) SetPolicy(names[i]);
        }
        var sy = h - bh * 1.2f;
        var sw = style.fontSize * 5f;
        if (GUI.Button(new Rect(8, sy, sw, bh), "prev", buttonStyle)) SelectTrack(trackSeed - 1);
        if (GUI.Button(new Rect(12 + sw, sy, sw, bh), "next", buttonStyle)) SelectTrack(trackSeed + 1);
        if (GUI.Button(new Rect(16 + 2 * sw, sy, sw * 1.6f, bh), "random track", buttonStyle))
            SelectTrack(UnityEngine.Random.Range(0, 1_000_000));
        if (GUI.Button(new Rect(20 + 3.6f * sw, sy, sw * 1.3f, bh), "restart", buttonStyle)) Restart();
    }

    static float bhOf(GUIStyle style) => style.fontSize * 2f;

    string DisplayName(string name)
    {
        if (name == "random") return "random actions";
        if (name == "human") return "human (arrows)";
        var i = System.Array.IndexOf(ModelNames, name);
        return i >= 0 && i < ModelLabels.Length && ModelLabels[i] != "" ? ModelLabels[i] : name;
    }

    /// <summary>ページのサムネイル用に、画面を 1 枚の JPEG に描いて保存し、終わる。-screenshot 保存先 [-screenshotAfter 秒]。</summary>
    IEnumerator CaptureAndQuit(string path, float after)
    {
        yield return new WaitForSecondsRealtime(after);
        yield return new WaitForEndOfFrame();
        var texture = ScreenCapture.CaptureScreenshotAsTexture();
        File.WriteAllBytes(path, texture.EncodeToJPG(90));
        Debug.Log($"[RaceDemo] screenshot written {path}");
        Application.Quit();
    }

    static void Label(Rect rect, string text, GUIStyle style, GUIStyle shadow)
    {
        GUI.Label(new Rect(rect.x + 1, rect.y + 1, rect.width, rect.height), text, shadow);
        GUI.Label(rect, text, style);
    }

    static string GetArg(string[] args, string name)
    {
        for (var i = 0; i < args.Length - 1; i++)
            if (args[i] == name) return args[i + 1];
        return null;
    }
}
