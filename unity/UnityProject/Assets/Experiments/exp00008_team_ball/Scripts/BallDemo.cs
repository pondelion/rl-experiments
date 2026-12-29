using System.Collections;
using System.IO;
using Unity.InferenceEngine;
using Unity.MLAgents.Policies;
using UnityEngine;

/// <summary>
/// デモ(ブラウザ・Windows)。学習のとき(BallTraining が働くとき)は何もしない。
///
/// 画面: 場を斜め上から見るカメラ。左上に両チームの方策・勝ち数・試合の時間・描画の速さ(fps)、下に切り替えのボタン。
/// チームごとの方策: 学習したモデル、手で書いた相手(追う + 守る / 追う 2 体)、ランダムな行動。
/// 「play as blue 0」: 青の 1 体を人が動かす(W/S 前後、A/D 左右、←/→ 向き、スペース 蹴る)。味方はそのチームの方策。
/// 配置: test の配置(番号 2,000,000〜)を順に。ボタンで前・次・やり直し。
/// ページの JS からは SetPolicy(名前) で青のチームの方策を変える。
/// 評価(-policy 名前 -evalOpponent chaser_keeper 等 -evalStart 最初の番号 -evalCount 数 -evalOut JSON): 番号の続く配置で、
///   方策が青で evalCount 試合、橙で evalCount 試合を戦い、方策から見た結果(1 勝ち・0 引き分け・−1 負け)を JSON に書いて終わる。
/// </summary>
public class BallDemo : MonoBehaviour
{
    public const int TestStart = 2_000_000, TestCount = 100;

    public BallArena Arena;
    public ModelAsset[] Models = new ModelAsset[0];
    public string[] ModelNames = new string[0];
    public string[] ModelLabels = new string[0];

    // チームの方策の選択肢: モデルの名前、"chaser_keeper"、"chaser_chaser"、"random"
    readonly string[] teamPolicy = { "random", "chaser_keeper" };
    bool humanBlue0;
    int layout;
    int blueWins, orangeWins, draws;
    string lastResult = "";
    float smoothedFrameSeconds = 1f / 60f;
    bool started;

    string evalOut, evalPolicy;
    int evalStart = TestStart, evalCount;
    readonly System.Collections.Generic.List<int> evalResults = new System.Collections.Generic.List<int>();

    void Start()
    {
        if (BallAgent.ManualPhysics) return;  // 学習中
        Arena.FallbackMatch = NextMatch;
        Arena.MatchFinished += OnMatchFinished;
        var args = System.Environment.GetCommandLineArgs();
        teamPolicy[0] = GetArg(args, "-blue") ?? (ModelNames.Length > 0 ? ModelNames[0] : "random");
        teamPolicy[1] = GetArg(args, "-orange") ?? (ModelNames.Length > 0 ? ModelNames[0] : "chaser_keeper");
        evalOut = GetArg(args, "-evalOut");
        if (evalOut != null)
        {
            evalPolicy = GetArg(args, "-policy");
            if (System.Array.IndexOf(ModelNames, evalPolicy) < 0) throw new System.ArgumentException($"unknown policy {evalPolicy}");
            teamPolicy[0] = evalPolicy;
            teamPolicy[1] = GetArg(args, "-evalOpponent") ?? "chaser_keeper";
            evalStart = int.Parse(GetArg(args, "-evalStart") ?? TestStart.ToString());
            evalCount = int.Parse(GetArg(args, "-evalCount") ?? TestCount.ToString());
            Time.timeScale = 20f;
            Application.targetFrameRate = -1;
            QualitySettings.vSyncCount = 0;
        }
        ApplyPolicies();
        var screenshot = GetArg(args, "-screenshot");
        if (screenshot != null)
            StartCoroutine(CaptureAndQuit(screenshot, float.Parse(GetArg(args, "-screenshotAfter") ?? "8", System.Globalization.CultureInfo.InvariantCulture)));
    }

    /// <summary>青のチームの方策を変える(ページの JS から SendMessage で呼ぶ)。</summary>
    public void SetPolicy(string name) => SetTeamPolicy(0, name);

    public void SetTeamPolicy(int team, string name)
    {
        teamPolicy[team] = name;
        ApplyPolicies();
    }

    /// <summary>選んだ方策を 4 体に入れる。モデルの体は InferenceOnly、それ以外は HeuristicOnly(BallAgent が手で書いた相手などに置き換える)。</summary>
    void ApplyPolicies()
    {
        SetBehaviors();
        blueWins = orangeWins = draws = 0;
        lastResult = "";
        // 起動の直後は、ML-Agents が最初の 1 歩で試合を始めるので、ここでは始め直さない
        if (started) Arena.Restart();
        started = true;
    }

    void SetBehaviors()
    {
        foreach (var agent in Arena.Agents)
        {
            var behavior = agent.GetComponent<BehaviorParameters>();
            var index = System.Array.IndexOf(ModelNames, teamPolicy[agent.Team]);
            var human = humanBlue0 && agent.Team == 0 && agent.Index == 0;
            if (index >= 0 && !human)
            {
                // モデルを先に入れる(モデルのないまま InferenceOnly にすると ML-Agents が例外を出す)
                agent.SetModel(behavior.BehaviorName, Models[index]);
                behavior.BehaviorType = BehaviorType.InferenceOnly;
            }
            else
            {
                behavior.BehaviorType = BehaviorType.HeuristicOnly;
            }
        }
    }

    /// <summary>次の試合: test の配置と、今の選択から決めた 4 体の動かし方。</summary>
    BallMatch NextMatch()
    {
        var controllers = new int[4];
        for (var i = 0; i < 4; i++)
        {
            var team = i / 2;
            var name = teamPolicy[team];
            BallAgent.Controller c;
            if (humanBlue0 && i == 0) c = BallAgent.Controller.Human;
            else if (System.Array.IndexOf(ModelNames, name) >= 0) c = BallAgent.Controller.Policy;
            else if (name == "random") c = BallAgent.Controller.Random;
            else if (name == "chaser_keeper") c = i % 2 == 0 ? BallAgent.Controller.Chaser : BallAgent.Controller.Keeper;
            else c = BallAgent.Controller.Chaser;
            controllers[i] = (int)c;
        }
        return new BallMatch { MatchId = layout, Seed = (evalOut != null ? evalStart : TestStart) + layout, Controllers = controllers };
    }

    void OnMatchFinished(int blue, float seconds)
    {
        if (blue > 0) blueWins++;
        else if (blue < 0) orangeWins++;
        else draws++;
        lastResult = (blue > 0 ? "blue scored" : blue < 0 ? "orange scored" : "draw (time up)") + $" in {seconds:F1} s";
        layout = (layout + 1) % TestCount;
        if (evalOut == null) return;
        // 評価: 方策の側から見た結果を記録する。青で evalCount 試合のあと、橙に入れ替えて同じ配置をもう一度
        var policyTeam = teamPolicy[0] == evalPolicy ? 0 : 1;
        evalResults.Add(policyTeam == 0 ? blue : -blue);
        layout = evalResults.Count % evalCount;
        if (evalResults.Count == evalCount)
        {
            (teamPolicy[0], teamPolicy[1]) = (teamPolicy[1], teamPolicy[0]);
            SetBehaviors();  // 次の試合は、この後すぐ(同じ物理の歩みの中で)始まる
        }
        else if (evalResults.Count == 2 * evalCount)
        {
            var score = 0f;
            foreach (var r in evalResults) score += (r + 1) / 2f;
            File.WriteAllText(evalOut, $"{{\"policy\": \"{evalPolicy}\", \"opponent\": \"{teamPolicy[0]}\", \"start\": {evalStart}, " +
                $"\"count\": {evalCount}, \"score\": {score / evalResults.Count:F4}, \"results\": [{string.Join(", ", evalResults)}]}}");
            Application.Quit();
        }
    }

    void Update()
    {
        smoothedFrameSeconds = Mathf.Lerp(smoothedFrameSeconds, Time.unscaledDeltaTime, 0.05f);
    }

    string DisplayName(string name)
    {
        var i = System.Array.IndexOf(ModelNames, name);
        if (i >= 0) return i < ModelLabels.Length && ModelLabels[i] != "" ? ModelLabels[i] : name;
        return name == "chaser_keeper" ? "bots: chaser + keeper" : name == "chaser_chaser" ? "bots: 2 chasers" : "random actions";
    }

    string NextChoice(string current)
    {
        var options = new System.Collections.Generic.List<string>(ModelNames) { "chaser_keeper", "chaser_chaser", "random" };
        return options[(options.IndexOf(current) + 1) % options.Count];
    }

    void OnGUI()
    {
        if (BallAgent.ManualPhysics) return;
        float w = Screen.width, h = Screen.height;
        var style = new GUIStyle(GUI.skin.label) { fontSize = Mathf.Max(12, (int)(h / 40)) };
        var line = style.fontSize * 1.35f;
        GUI.Label(new Rect(8, 6, w, line), $"BLUE: {DisplayName(teamPolicy[0])}{(humanBlue0 ? " (+ you as blue 0)" : "")}   vs   ORANGE: {DisplayName(teamPolicy[1])}", style);
        GUI.Label(new Rect(8, 6 + line, w, line), $"layout {TestStart + layout}   time {Arena.Elapsed:F1} / {BallArena.TimeLimit:F0} s   " +
                  $"blue {blueWins} - {orangeWins} orange (draws {draws})   render: {1f / Mathf.Max(smoothedFrameSeconds, 1e-4f):F0} fps", style);
        if (lastResult != "") GUI.Label(new Rect(8, 6 + 2 * line, w, line), $"last: {lastResult}", style);
        if (humanBlue0) GUI.Label(new Rect(8, 6 + 3 * line, w, line), "you: W/S forward/back, A/D sideways, arrows turn, space kick, Q/E kick 30 deg left/right", style);

        var button = new GUIStyle(GUI.skin.button) { fontSize = Mathf.Max(10, style.fontSize * 4 / 5) };
        var bh = style.fontSize * 1.8f;
        var y = h - bh - 8;
        var bw = Mathf.Min(w / 6.3f, style.fontSize * 11f);
        if (GUI.Button(new Rect(8, y, bw, bh), "blue: next policy", button)) SetTeamPolicy(0, NextChoice(teamPolicy[0]));
        if (GUI.Button(new Rect(12 + bw, y, bw, bh), "orange: next policy", button)) SetTeamPolicy(1, NextChoice(teamPolicy[1]));
        if (GUI.Button(new Rect(16 + 2 * bw, y, bw, bh), humanBlue0 ? "stop playing" : "play as blue 0", button))
        {
            humanBlue0 = !humanBlue0;
            ApplyPolicies();
        }
        if (GUI.Button(new Rect(20 + 3 * bw, y, bw * 0.6f, bh), "prev", button)) { layout = (layout + TestCount - 1) % TestCount; Arena.Restart(); }
        if (GUI.Button(new Rect(24 + 3.6f * bw, y, bw * 0.6f, bh), "next", button)) { layout = (layout + 1) % TestCount; Arena.Restart(); }
        if (GUI.Button(new Rect(28 + 4.2f * bw, y, bw * 0.8f, bh), "restart", button)) Arena.Restart();
    }

    /// <summary>ページのサムネイル用に、画面を 1 枚の JPEG に描いて保存し、終わる。</summary>
    IEnumerator CaptureAndQuit(string path, float after)
    {
        yield return new WaitForSecondsRealtime(after);
        yield return new WaitForEndOfFrame();
        var texture = ScreenCapture.CaptureScreenshotAsTexture();
        File.WriteAllBytes(path, texture.EncodeToJPG(90));
        Application.Quit();
    }

    static string GetArg(string[] args, string name)
    {
        for (var i = 0; i < args.Length - 1; i++)
            if (args[i] == name) return args[i + 1];
        return null;
    }
}
