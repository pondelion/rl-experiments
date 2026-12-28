using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using Unity.InferenceEngine;
using Unity.MLAgents.Policies;
using UnityEngine;
using Random = UnityEngine.Random;

/// <summary>
/// デモ(ブラウザ・Windows)と、Unity の中だけでの評価。学習のとき(FetchTraining が働くとき)は何もしない。
///
/// 画面: 台車を後ろから追うカメラ。右上に真上から見た部屋、左下に方策が見ている前方の画像(64 × 64)を重ねる。
///   左上に方策・配置・指示・結果・描画の速さ(fps)、下に指示の入力欄と切り替えのボタン。
/// 指示: 任意の英文を入力して「go」で始め直す。
///   - 単語の埋め込みを学習した方策(TokenCart): 文を小文字の単語に区切り、単語の表(FetchData.Vocab)の番号にする。
///     表にない単語は「知らない単語」の番号。12 単語より後ろは使わない
///   - 事前学習済みの文の埋め込みの方策(EmbedCart、名前が "minilm" で始まる): 文を all-MiniLM-L6-v2 で 384 次元にする
/// 方策: 学習したモデル、ランダムな行動、人の操作(矢印キー・WASD で動き、スペースでつかむ / 放す)。
/// 配置: test の配置(FetchData の "test")を順に。ボタンで前・次・ランダムな配置。
/// 評価(-policy 名前 -evalSplit 集まり -evalOut JSON): その集まりの配置 200 個を、決まった指示の文で 1 回ずつ動かし、
///   成功したか・判断の回数を JSON に書いて終わる(Python の評価と同じ配置・文)。
/// </summary>
public class FetchDemo : MonoBehaviour
{
    public FetchRoom Room;
    public FetchAgent TokenCart, EmbedCart;
    public Camera Follow, Overview, AgentView;

    public ModelAsset[] Models = new ModelAsset[0];
    public string[] ModelNames = new string[0];
    public string[] ModelLabels = new string[0];
    public ModelAsset MiniLM;
    public TextAsset MiniLMVocab;

    string policyName = "random";
    FetchAgent car;
    MiniLMEncoder encoder;
    FetchEpisode layout;
    string layoutLabel = "";
    int testIndex;
    string instruction = "", typed = "";
    string lastResult = "";
    int episodes, successes;
    float encodeMs = -1f;
    float smoothedFrameSeconds = 1f / 60f;
    bool started;

    static readonly float[] RoomSizes = { 8f, 12f, 16f };  // 8 m は学習と同じ。ほかは学習で見ていない広さ
    int roomSizeIndex;

    string evalOut;
    int evalSplit = -1, evalNext;
    readonly List<int> evalSuccess = new List<int>(), evalDecisions = new List<int>();

    void Start()
    {
        if (FetchAgent.ManualPhysics)
        {
            // 学習中: デモのカメラは描かない(学習の速さを変えない)
            foreach (var c in new[] { Follow, Overview, AgentView }) c.enabled = false;
            return;
        }
        foreach (var c in new[] { TokenCart, EmbedCart })
        {
            c.FallbackEpisode = () => layout;
            c.HeuristicAction = HeuristicAction;
            c.EpisodeFinished += OnEpisodeFinished;
        }
        var args = System.Environment.GetCommandLineArgs();
        evalOut = GetArg(args, "-evalOut");
        if (evalOut != null)
        {
            evalSplit = System.Array.IndexOf(FetchData.Splits, GetArg(args, "-evalSplit") ?? "test");
            Time.timeScale = 20f;
            Application.targetFrameRate = -1;
            QualitySettings.vSyncCount = 0;
            SelectEvalEpisode(0);
        }
        else
        {
            testIndex = int.Parse(GetArg(args, "-layout") ?? "0");  // 始めの配置(サムネイルを撮る配置を選ぶ用)
            SelectTestLayout(testIndex, false);
        }
        SetPolicy(GetArg(args, "-policy") ?? (ModelNames.Length > 0 ? ModelNames[0] : "random"));
        var screenshot = GetArg(args, "-screenshot");
        if (screenshot != null)
            StartCoroutine(CaptureAndQuit(screenshot, float.Parse(GetArg(args, "-screenshotAfter") ?? "8", CultureInfo.InvariantCulture)));
    }

    void OnDestroy() => encoder?.Dispose();

    bool UsesEmbedding(string name) => name.StartsWith("minilm");

    /// <summary>方策を切り替える。ページの JS から SendMessage で呼ぶ。</summary>
    public void SetPolicy(string name)
    {
        var index = System.Array.IndexOf(ModelNames, name);
        if (index < 0 && name != "human" && name != "random") name = "random";
        var embed = index >= 0 && UsesEmbedding(name);
        var next = embed ? EmbedCart : TokenCart;
        (embed ? TokenCart : EmbedCart).gameObject.SetActive(false);
        next.gameObject.SetActive(true);
        car = next;
        var behavior = car.GetComponent<BehaviorParameters>();
        if (index >= 0)
        {
            // モデルを先に入れる(モデルのないまま InferenceOnly にすると ML-Agents が例外を出す)
            car.SetModel(behavior.BehaviorName, Models[index]);
            behavior.BehaviorType = BehaviorType.InferenceOnly;
        }
        else behavior.BehaviorType = BehaviorType.HeuristicOnly;
        policyName = name;
        ApplyInstruction();
        if (started) Restart();
        started = true;
    }

    /// <summary>指示の文を変えて始め直す。ページの JS から SendMessage で呼ぶ。</summary>
    public void SetInstruction(string text)
    {
        instruction = text.Trim();
        typed = instruction;
        ApplyInstruction();
        Restart();
    }

    /// <summary>今の指示の文を、今の台車の入力(単語の番号、または文の埋め込み)にする。</summary>
    void ApplyInstruction()
    {
        layout.Tokens = Tokenize(instruction);
        if (car == EmbedCart)
        {
            if (encoder == null) encoder = new MiniLMEncoder(MiniLM, MiniLMVocab);
            var t = Time.realtimeSinceStartup;
            EmbedCart.LanguageEmbedding = encoder.Encode(instruction);
            encodeMs = (Time.realtimeSinceStartup - t) * 1000f;
            Debug.Log($"[FetchDemo] MiniLM encode {encodeMs:F0} ms: {instruction}");
        }
    }

    /// <summary>文 → 単語の番号の列(Python の instructions.tokenize と同じ番号。表にない単語は FetchData.UnknownId)。</summary>
    public static int[] Tokenize(string text)
    {
        var tokens = new int[FetchData.MaxTokens];
        var words = Words(text);
        for (var k = 0; k < words.Length && k < tokens.Length; k++)
        {
            var i = System.Array.IndexOf(FetchData.Vocab, words[k]);
            tokens[k] = i >= 0 ? i + 1 : FetchData.UnknownId;
        }
        return tokens;
    }

    /// <summary>文 → 小文字の単語(英字以外で区切る)。</summary>
    static string[] Words(string text) =>
        new string(text.ToLowerInvariant().Select(c => char.IsLetter(c) ? c : ' ').ToArray())
            .Split(new[] { ' ' }, System.StringSplitOptions.RemoveEmptyEntries);

    static FetchEpisode EpisodeAt(int index) => new FetchEpisode
    {
        Seed = FetchData.Episodes[index * 5],
        TargetColor = FetchData.Episodes[index * 5 + 1],
        TargetShape = FetchData.Episodes[index * 5 + 2],
        PadColor = FetchData.Episodes[index * 5 + 3],
        Look = FetchData.Episodes[index * 5 + 4],
    };

    void SelectTestLayout(int k, bool restart = true)
    {
        var n = FetchData.EpisodesPerSplit;
        testIndex = ((k % n) + n) % n;
        var index = System.Array.IndexOf(FetchData.Splits, "test") * n + testIndex;
        layout = EpisodeAt(index);
        layoutLabel = $"test layout {testIndex + 1}/{n}";
        instruction = typed = FetchData.Texts[index];
        if (car != null) ApplyInstruction();
        if (restart) Restart();
    }

    void SelectRandomLayout()
    {
        var color = Random.Range(0, FetchRoom.ColorNames.Length);
        var shape = Random.Range(0, FetchRoom.ShapeNames.Length);
        var pad = Random.Range(0, FetchRoom.ColorNames.Length);
        layout = new FetchEpisode { Seed = Random.Range(0, 1_000_000), TargetColor = color, TargetShape = shape, PadColor = pad, Look = 1 };
        layoutLabel = "random layout";
        instruction = typed = $"put the {FetchRoom.ColorNames[color]} {FetchRoom.ShapeNames[shape]} on the {FetchRoom.ColorNames[pad]} pad";
        ApplyInstruction();
        Restart();
    }

    void SelectEvalEpisode(int k)
    {
        evalNext = k;
        var index = evalSplit * FetchData.EpisodesPerSplit + k;
        layout = EpisodeAt(index);
        instruction = FetchData.Texts[index];
    }

    /// <summary>部屋の広さを切り替えて始め直す。ページの JS から SendMessage で呼べるよう、番号(0: 8 m, 1: 12 m, 2: 16 m)で受け取る。</summary>
    public void SetRoomSize(int index)
    {
        roomSizeIndex = Mathf.Clamp(index, 0, RoomSizes.Length - 1);
        var size = RoomSizes[roomSizeIndex];
        Room.Resize(size);
        if (Overview != null) Overview.orthographicSize = size / 2 + 0.3f;
        Restart();
    }

    void Restart()
    {
        lastResult = "";
        if (car != null) car.EndEpisodeWithoutCounting();
    }

    int HeuristicAction()
    {
        if (policyName == "random") return Random.Range(0, 6);
        if (Input.GetKey(KeyCode.Space)) return 5;
        if (Input.GetKey(KeyCode.UpArrow) || Input.GetKey(KeyCode.W)) return 1;
        if (Input.GetKey(KeyCode.DownArrow) || Input.GetKey(KeyCode.S)) return 2;
        if (Input.GetKey(KeyCode.LeftArrow) || Input.GetKey(KeyCode.A)) return 3;
        if (Input.GetKey(KeyCode.RightArrow) || Input.GetKey(KeyCode.D)) return 4;
        return 0;
    }

    string Describe(int obj) => obj < 0 ? "nothing"
        : $"the {FetchRoom.ColorNames[Room.ObjectColor[obj]]} {FetchRoom.ShapeNames[Room.ObjectShape[obj]]}";

    void OnEpisodeFinished(bool success, int decisions)
    {
        if (car == null || !car.CountEpisode) return;
        if (evalOut != null)
        {
            if (evalSuccess.Count >= FetchData.EpisodesPerSplit) return;
            evalSuccess.Add(success ? 1 : 0);
            evalDecisions.Add(decisions);
            if (evalSuccess.Count >= FetchData.EpisodesPerSplit) WriteEvalAndQuit();
            else
            {
                SelectEvalEpisode(evalNext + 1);
                ApplyInstruction();
            }
            return;
        }
        episodes++;
        if (success) successes++;
        if (car.LastPlacedObject >= 0 && decisions < FetchAgent.MaxDecisions)
        {
            var where = car.LastPlacedPad >= 0 ? $"the {FetchRoom.ColorNames[Room.PadColor[car.LastPlacedPad]]} pad" : "the floor";
            lastResult = $"placed {Describe(car.LastPlacedObject)} on {where} ({decisions * 0.2f:F1} s)";
        }
        else lastResult = "time up";
    }

    void WriteEvalAndQuit()
    {
        var json = "{\"policy\": \"" + policyName + "\", \"split\": \"" + FetchData.Splits[evalSplit] + "\", \"success\": [" +
                   string.Join(",", evalSuccess) + "], \"decisions\": [" + string.Join(",", evalDecisions) + "]}";
        File.WriteAllText(evalOut, json);
        Debug.Log($"[FetchDemo] eval written {evalOut}");
        Application.Quit();
    }

    void Update()
    {
        if (FetchAgent.ManualPhysics || car == null) return;
        smoothedFrameSeconds = Mathf.Lerp(smoothedFrameSeconds, Time.unscaledDeltaTime, 0.05f);
    }

    // 「つかむ / 置く」を選んだことを示す、台車の上の玉(方策のカメラには写らない層に置く)
    const int IndicatorLayer = 31;
    GameObject indicator;
    MaterialPropertyBlock indicatorBlock;

    void UpdateIndicator()
    {
        if (indicator == null)
        {
            indicator = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            Destroy(indicator.GetComponent<Collider>());
            indicator.layer = IndicatorLayer;
            indicator.transform.localScale = Vector3.one * 0.3f;
            indicator.GetComponent<Renderer>().sharedMaterial = car.transform.Find("Body").GetComponent<Renderer>().sharedMaterial;
            indicatorBlock = new MaterialPropertyBlock();
        }
        foreach (var c in new[] { TokenCart, EmbedCart })
        {
            var front = c != null ? c.GetComponentInChildren<Camera>(true) : null;
            if (front != null) front.cullingMask &= ~(1 << IndicatorLayer);
            if (AgentView != null) AgentView.cullingMask &= ~(1 << IndicatorLayer);
        }
        var shown = Time.time - car.LastGrabTime < 0.5f;
        indicator.SetActive(shown);
        if (!shown) return;
        indicator.transform.position = car.transform.position + Vector3.up * 0.7f - car.transform.forward * 0.15f;
        // 黄: つかもうとしたが何もつかめなかった、緑: つかんだ、水色: 置いた
        var color = car.LastGrabResult == 1 ? Color.green : car.LastGrabResult == 2 ? Color.cyan : Color.yellow;
        indicatorBlock.SetColor("_Color", color);
        indicator.GetComponent<Renderer>().SetPropertyBlock(indicatorBlock);
    }

    static readonly string[] ActionNames = { "stay", "forward", "back", "left", "right", "grab/release" };

    void LateUpdate()
    {
        if (FetchAgent.ManualPhysics || car == null) return;
        UpdateIndicator();
        var t = car.transform;
        var target = t.position - t.forward * 3.2f + Vector3.up * 2.6f;
        Follow.transform.position = Vector3.Lerp(Follow.transform.position, target, 1f - Mathf.Exp(-6f * Time.deltaTime));
        Follow.transform.LookAt(t.position + t.forward * 1.5f);
        if (AgentView != null && evalOut == null)
        {
            // 方策が見ている前方のカメラと同じ位置・向き・画角で、表示用に描く
            var front = car.GetComponentInChildren<Camera>(true);
            if (AgentView.targetTexture == null)
                AgentView.targetTexture = new RenderTexture(FetchSceneSize, FetchSceneSize, 16) { filterMode = FilterMode.Point };
            AgentView.transform.SetPositionAndRotation(front.transform.position, front.transform.rotation);
            AgentView.fieldOfView = front.fieldOfView;
        }
    }

    const int FetchSceneSize = 64;

    void OnGUI()
    {
        if (FetchAgent.ManualPhysics || car == null || evalOut != null) return;
        var w = Screen.width;
        var h = Screen.height;
        var style = new GUIStyle(GUI.skin.label) { fontSize = Mathf.Max(12, h / 42) };
        var shadow = new GUIStyle(style);
        shadow.normal.textColor = Color.black;
        var line = style.fontSize * 1.5f;
        var kind = System.Array.IndexOf(ModelNames, policyName) >= 0 ? "policy" : "baseline";
        Label(new Rect(8, 6, w, line), $"{kind}: {DisplayName(policyName)}   render: {1f / Mathf.Max(smoothedFrameSeconds, 1e-4f):F0} fps" +
              (car == EmbedCart && encodeMs >= 0 ? $"   MiniLM: {encodeMs:F0} ms" : ""), style, shadow);
        Label(new Rect(8, 6 + line, w, line), $"{layoutLabel}   time {car.Decisions * 0.2f:F1} / {FetchAgent.MaxDecisions * 0.2f:F0} s   " +
              $"holding: {Describe(car.Holding)}   action: {ActionNames[car.LastAction]}", style, shadow);
        Label(new Rect(8, 6 + 2 * line, w, line), $"instruction: \"{instruction}\"", style, shadow);
        if (car == TokenCart && kind == "policy")
        {
            // 単語の埋め込みを学習した方策が知らない単語(学習の文に出てこない単語)を [?] で示す
            var known = policyName.Contains("text_aug") ? FetchData.AugTrainWords : FetchData.TrainWords;
            var shown = Words(instruction).Take(FetchData.MaxTokens).Select(s => known.Contains(s) ? s : $"[{s}?]");
            Label(new Rect(8, 6 + 3 * line, w, line), "as the policy reads it: " + string.Join(" ", shown), style, shadow);
        }
        Label(new Rect(8, 6 + 4 * line, w, line), $"episodes {episodes}   matched the layout's goal {successes}" +
              (lastResult != "" ? $"   last: {lastResult}" : ""), style, shadow);

        var size = Mathf.Min(w, h) * 0.26f;
        if (AgentView != null && AgentView.targetTexture != null)
            GUI.DrawTexture(new Rect(8, h - style.fontSize * 5.2f - size - 8, size, size), AgentView.targetTexture);

        var buttonStyle = new GUIStyle(GUI.skin.button) { fontSize = Mathf.Max(10, style.fontSize * 4 / 5) };
        var fieldStyle = new GUIStyle(GUI.skin.textField) { fontSize = buttonStyle.fontSize };
        var bh = style.fontSize * 1.8f;
        var y0 = h - bh * 3.5f;
        typed = GUI.TextField(new Rect(8, y0, w * 0.6f, bh), typed, 120, fieldStyle);
        var enter = Event.current.type == EventType.KeyDown && Event.current.keyCode == KeyCode.Return;
        if (GUI.Button(new Rect(12 + w * 0.6f, y0, style.fontSize * 3f, bh), "go", buttonStyle) || enter) SetInstruction(typed);

        var names = new List<string>(ModelNames) { "random", "human" };
        var bw = Mathf.Min(w / (names.Count + 1f), style.fontSize * 9f);
        var y1 = h - bh * 2.3f;
        for (var i = 0; i < names.Count; i++)
        {
            var label = (names[i] == policyName ? "> " : "") + DisplayName(names[i]);
            if (GUI.Button(new Rect(8 + i * (bw + 4), y1, bw, bh), label, buttonStyle)) SetPolicy(names[i]);
        }
        var y2 = h - bh * 1.15f;
        var sw = style.fontSize * 5f;
        if (GUI.Button(new Rect(8, y2, sw, bh), "prev", buttonStyle)) SelectTestLayout(testIndex - 1);
        if (GUI.Button(new Rect(12 + sw, y2, sw, bh), "next", buttonStyle)) SelectTestLayout(testIndex + 1);
        if (GUI.Button(new Rect(16 + 2 * sw, y2, sw * 1.7f, bh), "random layout", buttonStyle)) SelectRandomLayout();
        if (GUI.Button(new Rect(20 + 3.7f * sw, y2, sw * 1.3f, bh), "restart", buttonStyle)) Restart();
        var roomLabel = $"room {RoomSizes[roomSizeIndex]:F0} m" + (roomSizeIndex == 0 ? " (training)" : " (unseen)");
        if (GUI.Button(new Rect(24 + 5f * sw, y2, sw * 2.6f, bh), roomLabel, buttonStyle))
            SetRoomSize((roomSizeIndex + 1) % RoomSizes.Length);
    }

    string DisplayName(string name)
    {
        if (name == "random") return "random actions";
        if (name == "human") return "human (arrows, space)";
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
        Debug.Log($"[FetchDemo] screenshot written {path}");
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
