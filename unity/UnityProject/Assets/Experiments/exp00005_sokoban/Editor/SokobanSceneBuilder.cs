using System;
using System.IO;
using System.Linq;
using Unity.InferenceEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// exp00005 の場面(倉庫番の盤面のエージェント・学習用の複製の係・デモの画面とカメラ)をコードで作って保存する。
/// あわせて、学習した方策の量子化と、場面への方策の割り当てもここで行う。
///
/// バッチモードの -executeMethod で使う:
///   SokobanSceneBuilder.Build                                   場面を作る(Levels/ の面の集まりをデモに登録する)
///   SokobanSceneBuilder.Quantize -model 元 -type Uint8 -out 先   方策の重みを 8 ビットにして .sentis で保存
///   SokobanSceneBuilder.AssignModels -models 名前=パス,... [-labels "a;b" -details "x;y"]
///                                                                方策を場面に割り当てる(ページで選べる一覧になる)
/// </summary>
public static class SokobanSceneBuilder
{
    const string Dir = "Assets/Experiments/exp00005_sokoban";
    public const string ScenePath = Dir + "/Scenes/Sokoban.unity";

    /// <summary>ML-Agents の Python 側で使う名前。</summary>
    public const string BehaviorName = "Sokoban";

    /// <summary>デモで選べる面の集まり(Levels/ のファイル名 → 画面の表示名)。順に並ぶ。</summary>
    static readonly (string file, string name)[] LevelSetFiles =
    {
        ("boxes1_test.txt", "1 box"),
        ("boxes2_test.txt", "2 boxes"),
        ("boxes3_test.txt", "3 boxes"),
        ("boxoban_unfiltered_test.txt", "Boxoban test"),
        ("boxoban_medium_valid_000.txt", "Boxoban medium"),
        ("boxoban_hard_000.txt", "Boxoban hard"),
    };

    [MenuItem("RL Experiments/exp00005/Build Scene")]
    public static void Build()
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        RenderSettings.skybox = null;
        RenderSettings.ambientMode = AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(0.5f, 0.5f, 0.55f);

        var sun = new GameObject("Sun").AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.intensity = 1.0f;
        sun.shadows = LightShadows.Soft;
        sun.transform.rotation = Quaternion.Euler(55, -30, 0);

        // ---- 盤面 1 つ = エージェント 1 体(学習のときは SokobanTraining が複製する) ----
        var agentObj = new GameObject("Board0");
        var agent = agentObj.AddComponent<SokobanAgent>();
        var behavior = agentObj.GetComponent<BehaviorParameters>();
        behavior.BehaviorName = BehaviorName;
        behavior.BrainParameters.VectorObservationSize = SokobanAgent.Cells;
        behavior.BrainParameters.ActionSpec = ActionSpec.MakeDiscrete(5);
        // 毎回の手で行動を決める(倉庫番は 1 手 = 1 回の判断)
        var requester = agentObj.AddComponent<DecisionRequester>();
        requester.DecisionPeriod = 1;
        requester.TakeActionsBetweenDecisions = false;

        var training = new GameObject("Training").AddComponent<SokobanTraining>();
        training.Template = agent;

        // ---- デモ(学習中は何もしない) ----
        var demo = new GameObject("Demo").AddComponent<SokobanDemo>();
        demo.Agent = agent;
        var camera = new GameObject("View").AddComponent<Camera>();
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(0.12f, 0.13f, 0.16f);
        camera.fieldOfView = 50;
        camera.gameObject.AddComponent<AudioListener>();
        demo.View = camera;
        demo.WallMaterial = SaveMaterial("Wall", new Color(0.45f, 0.45f, 0.5f));
        demo.FloorMaterial = SaveMaterial("Floor", new Color(0.82f, 0.8f, 0.74f));
        demo.TargetMaterial = SaveMaterial("Target", new Color(0.9f, 0.2f, 0.2f));
        demo.BoxMaterial = SaveMaterial("Box", new Color(0.65f, 0.42f, 0.2f));
        demo.BoxOnTargetMaterial = SaveMaterial("BoxOnTarget", new Color(0.25f, 0.75f, 0.3f));
        demo.PlayerMaterial = SaveMaterial("Player", new Color(0.2f, 0.45f, 0.95f));

        demo.LevelSets = LevelSetFiles.Select(f =>
        {
            var path = $"{Dir}/Levels/{f.file}";
            AssetDatabase.ImportAsset(path);
            return AssetDatabase.LoadAssetAtPath<TextAsset>(path) ?? throw new ArgumentException($"level file not found: {path}");
        }).ToArray();
        demo.LevelSetNames = LevelSetFiles.Select(f => f.name).ToArray();

        Directory.CreateDirectory(Path.GetDirectoryName(ScenePath));
        EditorSceneManager.SaveScene(scene, ScenePath);
        Debug.Log($"[SokobanSceneBuilder] saved {ScenePath}");
    }

    /// <summary>方策の重みを Inference Engine の機能(ModelQuantizer)で量子化して、.sentis で保存する(exp00002 と同じ)。</summary>
    public static void Quantize()
    {
        var src = GetArg("-model");
        var type = (QuantizationType)Enum.Parse(typeof(QuantizationType), GetArg("-type"));
        var dst = GetArg("-out");
        AssetDatabase.ImportAsset(src);
        var asset = AssetDatabase.LoadAssetAtPath<ModelAsset>(src) ?? throw new ArgumentException($"model not found: {src}");
        var model = ModelLoader.Load(asset);
        ModelQuantizer.QuantizeWeights(type, ref model);
        ModelWriter.Save(dst, model);
        AssetDatabase.ImportAsset(dst);
        Debug.Log($"[SokobanSceneBuilder] quantized {src} -> {dst} ({type})");
    }

    /// <summary>
    /// 方策を場面に割り当てる。-models "a=Assets/.../a.onnx,b=Assets/.../b.sentis" の順がページの一覧になり、
    /// 最初のものが起動時の方策になる。-labels "a;b" -details "x;y" で、画面の中のボタンの表示名と成績を決める。
    /// </summary>
    public static void AssignModels()
    {
        var pairs = GetArg("-models").Split(',').Select(p => p.Split('=')).ToArray();
        var scene = EditorSceneManager.OpenScene(ScenePath);
        var demo = UnityEngine.Object.FindFirstObjectByType<SokobanDemo>();
        demo.ModelNames = pairs.Select(p => p[0]).ToArray();
        demo.ModelLabels = OptionalArg("-labels")?.Split(';') ?? new string[0];
        demo.ModelDetails = OptionalArg("-details")?.Split(';') ?? new string[0];
        demo.Models = pairs.Select(p =>
        {
            AssetDatabase.ImportAsset(p[1]);
            return AssetDatabase.LoadAssetAtPath<ModelAsset>(p[1]) ?? throw new ArgumentException($"model not found: {p[1]}");
        }).ToArray();
        EditorUtility.SetDirty(demo);
        EditorSceneManager.SaveScene(scene);
        Debug.Log($"[SokobanSceneBuilder] assigned {string.Join(", ", demo.ModelNames)}");
    }

    static Material SaveMaterial(string name, Color color)
    {
        var material = new Material(Shader.Find("Standard")) { color = color };
        var path = $"{Dir}/Materials/{name}.mat";
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        AssetDatabase.DeleteAsset(path);
        AssetDatabase.CreateAsset(material, path);
        return material;
    }

    static string GetArg(string name) => OptionalArg(name) ?? throw new ArgumentException($"missing argument {name}");

    static string OptionalArg(string name)
    {
        var args = Environment.GetCommandLineArgs();
        var i = Array.IndexOf(args, name);
        return i < 0 || i + 1 >= args.Length ? null : args[i + 1];
    }
}
