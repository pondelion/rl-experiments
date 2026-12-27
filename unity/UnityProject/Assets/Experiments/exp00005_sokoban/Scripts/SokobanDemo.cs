using System.Collections.Generic;
using System.IO;
using System.Linq;
using Unity.InferenceEngine;
using Unity.MLAgents;
using Unity.MLAgents.Policies;
using UnityEngine;

/// <summary>
/// 学習以外のとき(ブラウザのデモ、Unity の中だけでの評価)の画面・面の選び方・方策の切り替え。学習中は何もしない。
///
/// 画面: 盤面を斜め上から見た 3D の図(灰 壁、赤い四角 目標、茶 箱、緑 目標の上の箱、青 人)。
///   左上に方策・面・箱の数・手数・解けた数・描画の速さ(fps)、下に切り替えのボタンを出す。
/// 面: LevelSets の面の集まり(テキスト。Boxoban と同じ形式)から順に出す。ボタンかキーで集まり・面を選べる
///   (N 次の面、P 前の面、R やり直し)。解けるか 120 手で打ち切られると、少し止めてから次の面に進む。
/// 方策の切り替え: ページの JS から SendMessage("Demo", "SetPolicy", "名前") で呼ぶ。
///   名前は Models に入れたモデルの名前、"random"(1 手ごとに 5 つの行動から一様にランダム)、"human"(矢印キーか W/A/S/D)。
///   画面の中のボタンと数字キー(1, 2, ...)でも切り替えられる。
///
/// Unity の中だけでの評価(バッチモードのビルドで使う):
///   -policy 名前 -evalSet 面の集まりの名前 -evalCount 面の数 -evalOut 結果の JSON のパス
/// を付けて起動すると、集まりの最初から面を 1 つずつ解かせ、解けたか・手数を JSON に書いて終わる。
/// </summary>
public class SokobanDemo : MonoBehaviour
{
    public SokobanAgent Agent;
    public Camera View;

    [Header("面の集まり(Boxoban と同じ形式のテキスト)")]
    public TextAsset[] LevelSets = new TextAsset[0];
    public string[] LevelSetNames = new string[0];

    [Header("方策(SokobanSceneBuilder.AssignModels で設定する)")]
    public ModelAsset[] Models = new ModelAsset[0];
    public string[] ModelNames = new string[0];
    public string[] ModelLabels = new string[0];
    public string[] ModelDetails = new string[0];

    [Header("表示")]
    public Material WallMaterial, FloorMaterial, TargetMaterial, BoxMaterial, BoxOnTargetMaterial, PlayerMaterial;

    /// <summary>方策が動かすときの 1 手の間隔(秒)。</summary>
    public float StepInterval = 0.25f;

    /// <summary>エピソードが終わってから次の面を出すまでの間(秒)。</summary>
    public float PauseAfterEpisode = 1.2f;

    BehaviorParameters behavior;
    string policyName = "";
    List<string>[] sets;
    int setIndex, levelIndex;
    bool advanceOnFinish = true;
    int episodes, solvedEpisodes;
    string lastResult = "";
    float stepTimer, pauseTimer;
    int pendingHumanAction;
    float smoothedFrameSeconds = 1f / 60f;

    // 表示用の物
    Transform boardRoot;
    readonly Dictionary<int, Transform> boxAt = new Dictionary<int, Transform>();
    Transform player;

    // Unity の中だけでの評価
    string evalOut;
    int evalCount;
    readonly List<int> evalSolved = new List<int>(), evalMoves = new List<int>();
    float evalStartTime;

    bool training;

    void Start()
    {
        training = Academy.Instance.IsCommunicatorOn;
        if (training)
        {
            if (View != null) View.enabled = false;
            enabled = false;
            return;
        }
        behavior = Agent.GetComponent<BehaviorParameters>();
        sets = LevelSets.Select(t => ParseLevels(t.text)).ToArray();
        Academy.Instance.AutomaticSteppingEnabled = false;

        Agent.FallbackLevel = NextLevel;
        Agent.HeuristicAction = HeuristicAction;
        Agent.LevelLoaded += RebuildBoard;
        Agent.EpisodeFinished += OnEpisodeFinished;

        var args = System.Environment.GetCommandLineArgs();
        SetPolicy(GetArg(args, "-policy") ?? (ModelNames.Length > 0 ? ModelNames[0] : "random"));

        var screenshot = GetArg(args, "-screenshot");
        if (screenshot != null)
            StartCoroutine(CaptureAndQuit(screenshot, float.Parse(GetArg(args, "-screenshotAfter") ?? "5")));

        evalOut = GetArg(args, "-evalOut");
        if (evalOut != null)
        {
            var setName = GetArg(args, "-evalSet");
            setIndex = setName != null ? System.Array.IndexOf(LevelSetNames, setName) : 0;
            if (setIndex < 0) throw new System.ArgumentException($"unknown level set {setName}");
            evalCount = Mathf.Min(int.Parse(GetArg(args, "-evalCount") ?? "1000"), sets[setIndex].Count);
            evalStartTime = Time.realtimeSinceStartup;
            Application.targetFrameRate = -1;
            QualitySettings.vSyncCount = 0;
            if (View != null) View.enabled = false;
            return;
        }
        // 最初の手を進めるまで ML-Agents はエピソードを始めないので、表示のために同じ面を先に読んでおく
        // (最初の手のときに、エピソードの始めとして同じ面がもう一度読まれる)
        Agent.Load(NextLevel().Item2);
        RebuildBoard();
    }

    /// <summary>Boxoban と同じ形式(「; 番号」の行の後に 10 行の盤面)のテキストから、面の文字列(100 文字)の列を作る。</summary>
    public static List<string> ParseLevels(string text)
    {
        var levels = new List<string>();
        var rows = new List<string>();
        foreach (var raw in text.Split('\n'))
        {
            var line = raw.TrimEnd('\r');
            if (line.StartsWith(";"))
            {
                Flush();
                continue;
            }
            if (line.Length == 0) continue;
            rows.Add(line.PadRight(SokobanAgent.Size).Substring(0, SokobanAgent.Size));
        }
        Flush();
        return levels;

        void Flush()
        {
            if (rows.Count == SokobanAgent.Size) levels.Add(string.Concat(rows));
            rows.Clear();
        }
    }

    (int, string) NextLevel()
    {
        var list = sets[setIndex];
        return (levelIndex, list[levelIndex % list.Count]);
    }

    void OnEpisodeFinished(bool solved, int moves)
    {
        if (evalOut != null)
        {
            evalSolved.Add(solved ? 1 : 0);
            evalMoves.Add(moves);
            levelIndex++;
            if (evalSolved.Count >= evalCount) WriteEvalAndQuit();
            return;
        }
        if (!advanceOnFinish)
        {
            // ボタン・キーで面を選んだとき: 数えずに、選んだ面へ
            advanceOnFinish = true;
            return;
        }
        episodes++;
        if (solved) solvedEpisodes++;
        lastResult = solved ? $"solved in {moves} moves" : $"not solved ({moves} moves)";
        levelIndex = (levelIndex + 1) % sets[setIndex].Count;
        pauseTimer = PauseAfterEpisode;
    }

    /// <summary>面を選び直す(今のエピソードは数えずに終える)。</summary>
    void SelectLevel(int set, int index)
    {
        setIndex = set;
        var n = sets[setIndex].Count;
        levelIndex = ((index % n) + n) % n;
        advanceOnFinish = false;
        lastResult = "";
        Agent.EndEpisode();
    }

    int HeuristicAction()
    {
        if (policyName == "random") return UnityEngine.Random.Range(0, 5);
        var a = pendingHumanAction;
        pendingHumanAction = 0;
        return a;
    }

    /// <summary>方策を切り替える。ページの JS から SendMessage で呼ぶ。</summary>
    public void SetPolicy(string name)
    {
        if (name == "human" || name == "random")
        {
            behavior.BehaviorType = BehaviorType.HeuristicOnly;
            policyName = name;
            return;
        }
        var index = System.Array.IndexOf(ModelNames, name);
        if (index < 0)
        {
            Debug.LogError($"[SokobanDemo] unknown policy {name}");
            return;
        }
        // Python の評価と同じく、方策の確率どおりに行動を選ぶ
        behavior.DeterministicInference = false;
        // 先にモデルを渡す(モデルがないまま InferenceOnly にすると、ML-Agents が例外を出す)
        Agent.SetModel(behavior.BehaviorName, Models[index], InferenceDevice.Burst);
        behavior.BehaviorType = BehaviorType.InferenceOnly;
        policyName = name;
    }

    void Update()
    {
        if (evalOut != null)
        {
            // 評価: 描画を待たずに、1 フレームで多くの手を進める
            for (var i = 0; i < 500 && evalOut != null; i++) Academy.Instance.EnvironmentStep();
            return;
        }

        var names = PolicyChoices();
        for (var i = 0; i < names.Length && i < 9; i++)
            if (Input.GetKeyDown(KeyCode.Alpha1 + i) && names[i] != policyName)
                SetPolicy(names[i]);
        if (Input.GetKeyDown(KeyCode.N)) SelectLevel(setIndex, levelIndex + 1);
        if (Input.GetKeyDown(KeyCode.P)) SelectLevel(setIndex, levelIndex - 1);
        if (Input.GetKeyDown(KeyCode.R)) SelectLevel(setIndex, levelIndex);

        if (pauseTimer > 0)
        {
            pauseTimer -= Time.deltaTime;
            return;
        }
        if (policyName == "human")
        {
            var a = Input.GetKeyDown(KeyCode.UpArrow) || Input.GetKeyDown(KeyCode.W) ? 1
                  : Input.GetKeyDown(KeyCode.DownArrow) || Input.GetKeyDown(KeyCode.S) ? 2
                  : Input.GetKeyDown(KeyCode.LeftArrow) || Input.GetKeyDown(KeyCode.A) ? 3
                  : Input.GetKeyDown(KeyCode.RightArrow) || Input.GetKeyDown(KeyCode.D) ? 4 : 0;
            if (a != 0)
            {
                pendingHumanAction = a;
                StepOnce();
            }
            return;
        }
        stepTimer += Time.deltaTime;
        if (stepTimer >= StepInterval)
        {
            stepTimer = 0;
            StepOnce();
        }
    }

    void StepOnce()
    {
        Academy.Instance.EnvironmentStep();
        // 押した箱の表示を動かす(箱の物は、押された先のマスに付け替える)
        if (Agent.LastPushFrom >= 0 && boxAt.TryGetValue(Agent.LastPushFrom, out var box))
        {
            boxAt.Remove(Agent.LastPushFrom);
            boxAt[Agent.LastPushTo] = box;
        }
    }

    // ---- 表示 ----

    Vector3 CellPosition(int cell, float height)
    {
        var row = cell / SokobanAgent.Size;
        var col = cell % SokobanAgent.Size;
        return new Vector3(col, height, SokobanAgent.Size - 1 - row);
    }

    /// <summary>面を読み込んだときに、壁・床・目標・箱・人を作り直す。</summary>
    void RebuildBoard()
    {
        if (evalOut != null) return;
        if (boardRoot != null) Destroy(boardRoot.gameObject);
        boardRoot = new GameObject("Board").transform;
        boxAt.Clear();
        for (var i = 0; i < SokobanAgent.Cells; i++)
        {
            if (Agent.Walls[i])
            {
                // 外周だけの壁(盤面の外側にあたる)は低く描き、内側の壁を目立たせる
                Tile(PrimitiveType.Cube, CellPosition(i, 0.4f), new Vector3(1f, 0.8f, 1f), WallMaterial);
                continue;
            }
            Tile(PrimitiveType.Cube, CellPosition(i, -0.05f), new Vector3(0.98f, 0.1f, 0.98f), FloorMaterial);
            if (Agent.Targets[i])
                Tile(PrimitiveType.Cube, CellPosition(i, 0.01f), new Vector3(0.6f, 0.02f, 0.6f), TargetMaterial);
            if (Agent.Boxes[i])
                boxAt[i] = Tile(PrimitiveType.Cube, CellPosition(i, 0.35f), new Vector3(0.7f, 0.7f, 0.7f), BoxMaterial);
        }
        player = Tile(PrimitiveType.Capsule, CellPosition(Agent.PlayerCell, 0.45f), new Vector3(0.5f, 0.45f, 0.5f), PlayerMaterial);
    }

    Transform Tile(PrimitiveType type, Vector3 position, Vector3 scale, Material material)
    {
        var obj = GameObject.CreatePrimitive(type);
        Destroy(obj.GetComponent<Collider>());
        obj.transform.SetParent(boardRoot, false);
        obj.transform.localPosition = position;
        obj.transform.localScale = scale;
        obj.GetComponent<Renderer>().sharedMaterial = material;
        return obj.transform;
    }

    void LateUpdate()
    {
        smoothedFrameSeconds = Mathf.Lerp(smoothedFrameSeconds, Time.unscaledDeltaTime, 0.05f);
        if (evalOut != null || boardRoot == null) return;
        // 人と箱を、今のマスへなめらかに動かす
        var k = 1f - Mathf.Exp(-Time.deltaTime * 25f);
        player.localPosition = Vector3.Lerp(player.localPosition, CellPosition(Agent.PlayerCell, 0.45f), k);
        foreach (var pair in boxAt)
        {
            pair.Value.localPosition = Vector3.Lerp(pair.Value.localPosition, CellPosition(pair.Key, 0.35f), k);
            pair.Value.GetComponent<Renderer>().sharedMaterial = Agent.Targets[pair.Key] ? BoxOnTargetMaterial : BoxMaterial;
        }
        // 盤面全体が画面に入るように、斜め上から見る
        var center = new Vector3((SokobanAgent.Size - 1) / 2f, 0, (SokobanAgent.Size - 1) / 2f);
        View.transform.position = center + new Vector3(0, 11.5f, -6.5f);
        View.transform.LookAt(center + new Vector3(0, 0, 0.6f));
    }

    void OnGUI()
    {
        if (evalOut != null) return;
        var w = Screen.width;
        var h = Screen.height;
        var style = new GUIStyle(GUI.skin.label) { fontSize = Mathf.Max(12, h / 40) };
        var shadow = new GUIStyle(style) { normal = { textColor = Color.black } };
        var line = style.fontSize * 1.6f;

        var kind = policyName == "human" ? "manual" : policyName == "random" ? "baseline" : "model";
        Label(new Rect(8, 6, w, line), $"{kind}: {DisplayName(policyName)}   render: {1f / Mathf.Max(smoothedFrameSeconds, 1e-4f):F0} fps", style, shadow);
        Label(new Rect(8, 6 + line, w, line),
              $"levels: {LevelSetNames[setIndex]}   level #{levelIndex} / {sets[setIndex].Count}   " +
              $"boxes on target: {Agent.BoxesOnTarget}/{Agent.BoxCount}   moves: {Agent.Moves}/{SokobanAgent.MaxMoves}", style, shadow);
        Label(new Rect(8, 6 + 2 * line, w, line),
              $"solved: {solvedEpisodes}/{episodes}   {lastResult}", style, shadow);
        Label(new Rect(8, 6 + 3 * line, w, line),
              policyName == "human" ? "arrow keys or W/A/S/D: move (push boxes, cannot pull)   N/P: next/previous level   R: restart"
                                    : "N/P: next/previous level   R: restart", style, shadow);

        var buttonStyle = new GUIStyle(GUI.skin.button) { fontSize = Mathf.Max(10, style.fontSize * 4 / 5) };
        var groupWidth = style.fontSize * 4.5f;
        var gap = 6f;
        var bh = style.fontSize * 2.9f;

        // 方策の切り替え(下の行。数字キー 1, 2, ... でも選べる)
        var names = PolicyChoices();
        var bw = Mathf.Max(60f, (w - 16 - 3 * groupWidth - gap * (names.Length + 3)) / Mathf.Max(names.Length, 1));
        var y = h - bh - 8;
        var x = 8f;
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
            if (GUI.Button(new Rect(x, y, bw, bh), label, buttonStyle)) SetPolicy(names[i]);
            x += bw + gap;
        }

        // 面の集まりと面の選択(その上の行)
        var sh = line * 1.4f;
        var sy = y - sh - 8;
        x = 8f;
        Label(new Rect(x, sy, groupWidth, sh), "Levels:", style, shadow);
        x += groupWidth;
        var sw = Mathf.Max(70f, (w * 0.62f - groupWidth) / Mathf.Max(LevelSetNames.Length, 1) - gap);
        for (var i = 0; i < LevelSetNames.Length; i++)
        {
            if (GUI.Button(new Rect(x, sy, sw, sh), (i == setIndex ? "> " : "") + LevelSetNames[i], buttonStyle))
                SelectLevel(i, 0);
            x += sw + gap;
        }
        x += gap * 2;
        if (GUI.Button(new Rect(x, sy, sh * 2.2f, sh), "prev", buttonStyle)) SelectLevel(setIndex, levelIndex - 1);
        x += sh * 2.2f + gap;
        if (GUI.Button(new Rect(x, sy, sh * 2.2f, sh), "next", buttonStyle)) SelectLevel(setIndex, levelIndex + 1);
        x += sh * 2.2f + gap;
        if (GUI.Button(new Rect(x, sy, sh * 2.6f, sh), "restart", buttonStyle)) SelectLevel(setIndex, levelIndex);
    }

    /// <summary>画面のボタン・数字キーで選べる方策(割り当てた方策の後に、ランダムな行動、人の操作)。</summary>
    string[] PolicyChoices()
    {
        var names = new List<string>(ModelNames) { "random", "human" };
        return names.ToArray();
    }

    string DisplayName(string name)
    {
        if (name == "human") return "keyboard";
        if (name == "random") return "random actions";
        var index = System.Array.IndexOf(ModelNames, name);
        return index >= 0 && index < ModelLabels.Length ? ModelLabels[index] : name;
    }

    void WriteEvalAndQuit()
    {
        var seconds = (Time.realtimeSinceStartup - evalStartTime).ToString("F1", System.Globalization.CultureInfo.InvariantCulture);
        var json = $"{{\"policy\":\"{policyName}\",\"set\":\"{LevelSetNames[setIndex]}\",\"levels\":{evalSolved.Count}," +
                   $"\"solved\":[{string.Join(",", evalSolved)}],\"moves\":[{string.Join(",", evalMoves)}],\"seconds\":{seconds}}}";
        File.WriteAllText(evalOut, json);
        Debug.Log($"[SokobanDemo] eval written {evalOut}");
        evalOut = null;
        Application.Quit();
    }

    /// <summary>ページのサムネイル用に、画面を 1 枚の JPEG に描いて保存し、終わる。-screenshot 保存先 [-screenshotAfter 秒]。</summary>
    System.Collections.IEnumerator CaptureAndQuit(string path, float afterSeconds)
    {
        yield return new WaitForSeconds(afterSeconds);
        yield return new WaitForEndOfFrame();
        const int w = 1280, h = 720;
        var rt = RenderTexture.GetTemporary(w, h, 24);
        View.targetTexture = rt;
        View.Render();
        View.targetTexture = null;
        RenderTexture.active = rt;
        var image = new Texture2D(w, h, TextureFormat.RGB24, false);
        image.ReadPixels(new Rect(0, 0, w, h), 0, 0);
        image.Apply();
        RenderTexture.active = null;
        RenderTexture.ReleaseTemporary(rt);
        File.WriteAllBytes(path, image.EncodeToJPG(85));
        Debug.Log($"[SokobanDemo] screenshot written {path}");
        Application.Quit();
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
