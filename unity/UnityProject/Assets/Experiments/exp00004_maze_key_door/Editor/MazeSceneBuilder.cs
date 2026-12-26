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
/// exp00004 の場面(迷路の壁・床・鍵・扉・出口・エージェント・表示用のカメラ)をコードで作って保存する。
/// あわせて、学習した方策の量子化と、場面への方策の割り当てもここで行う。
///
/// バッチモードの -executeMethod で使う:
///   MazeSceneBuilder.Build                                   場面を作る
///   MazeSceneBuilder.Quantize -model 元 -type Uint8 -out 先   方策の重みを 8 ビットにして .sentis で保存
///   MazeSceneBuilder.AssignModels -models 名前=パス,... [-labels "a;b" -details "x;y"]
///                                                            方策を場面に割り当てる(ページで選べる一覧になる)
/// </summary>
public static class MazeSceneBuilder
{
    const string Dir = "Assets/Experiments/exp00004_maze_key_door";
    public const string ScenePath = Dir + "/Scenes/MazeKeyDoor.unity";

    /// <summary>ML-Agents の Python 側で使う名前。</summary>
    public const string BehaviorName = "MazeRunner";

    const float WallHeight = 2f, WallThickness = 0.2f;

    [MenuItem("RL Experiments/exp00004/Build Scene")]
    public static void Build()
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        RenderSettings.skybox = null;
        RenderSettings.ambientMode = AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(0.45f, 0.45f, 0.5f);

        var sun = new GameObject("Sun").AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.shadows = LightShadows.Soft;
        sun.transform.rotation = Quaternion.Euler(60, 30, 0);

        // ---- 迷路: 最も大きい迷路(MazeRoom.MaxSize = 14 x 14)の分の壁を全部作る。表示・非表示は MazeRoom が迷路ごとに切り替える ----
        var room = new GameObject("Maze").AddComponent<MazeRoom>();
        var n = MazeRoom.MaxSize;
        var cell = room.CellSize;
        var floor = Primitive(PrimitiveType.Plane, "Floor", room.transform, Vector3.zero, Vector3.one);
        floor.GetComponent<Renderer>().sharedMaterial = SaveMaterial("Floor", new Color(0.45f, 0.45f, 0.42f));
        room.Floor = floor.transform;

        var wallMaterial = SaveMaterial("Wall", new Color(0.55f, 0.6f, 0.75f));
        var walls = new GameObject("Walls").transform;
        walls.SetParent(room.transform, false);
        room.HorizontalWalls = new GameObject[(n + 1) * n];
        for (var r = 0; r <= n; r++)
            for (var c = 0; c < n; c++)
                room.HorizontalWalls[r * n + c] = Wall($"H{r}_{c}", walls, new Vector3((c + 0.5f) * cell, WallHeight / 2, r * cell),
                    new Vector3(cell + WallThickness, WallHeight, WallThickness), wallMaterial);
        room.VerticalWalls = new GameObject[n * (n + 1)];
        for (var r = 0; r < n; r++)
            for (var c = 0; c <= n; c++)
                room.VerticalWalls[r * (n + 1) + c] = Wall($"V{r}_{c}", walls, new Vector3(c * cell, WallHeight / 2, (r + 0.5f) * cell),
                    new Vector3(WallThickness, WallHeight, cell + WallThickness), wallMaterial);

        // 鍵: 黄色の球(直径 0.4 m)。通り抜けられるよう、当たり判定はトリガー(光線には当たる)
        var key = Primitive(PrimitiveType.Sphere, "Key", room.transform, Vector3.zero, Vector3.one * 0.4f);
        key.GetComponent<Collider>().isTrigger = true;
        key.GetComponent<Renderer>().sharedMaterial = SaveMaterial("Key", new Color(1f, 0.85f, 0.1f));
        room.Key = key.transform;

        // 扉: 出口の部屋の入口をふさぐ橙の板(通れない)
        var door = Primitive(PrimitiveType.Cube, "Door", room.transform, Vector3.zero, new Vector3(cell - WallThickness, WallHeight, 0.25f));
        door.GetComponent<Renderer>().sharedMaterial = SaveMaterial("Door", new Color(1f, 0.5f, 0.15f));
        room.Door = door.transform;

        // 出口: 緑の柱(直径 0.6 m、高さ 1.5 m)。中に入れるよう、当たり判定はトリガー
        var exit = Primitive(PrimitiveType.Cylinder, "Exit", room.transform, Vector3.zero, new Vector3(0.6f, 0.75f, 0.6f));
        UnityEngine.Object.DestroyImmediate(exit.GetComponent<Collider>()); // 円柱の既定の当たり判定(カプセル)を箱に替える
        exit.AddComponent<BoxCollider>().isTrigger = true;
        exit.GetComponent<Renderer>().sharedMaterial = SaveMaterial("Exit", new Color(0.2f, 0.9f, 0.4f));
        room.Exit = exit.transform;

        // ---- エージェント: 高さ 1.6 m・半径 0.35 m の体。青いカプセルと、前を示す小さな箱 ----
        var agentObj = new GameObject("Agent");
        agentObj.transform.SetParent(room.transform, false);
        agentObj.transform.localPosition = new Vector3(cell / 2, 0.8f, cell / 2);
        var controller = agentObj.AddComponent<CharacterController>();
        controller.height = 1.6f;
        controller.radius = 0.35f;
        var bodyMaterial = SaveMaterial("Body", new Color(0.2f, 0.45f, 0.95f));
        var body = Primitive(PrimitiveType.Capsule, "Body", agentObj.transform, Vector3.zero, new Vector3(0.7f, 0.8f, 0.7f));
        var nose = Primitive(PrimitiveType.Cube, "Nose", agentObj.transform, new Vector3(0, 0.3f, 0.35f), new Vector3(0.25f, 0.15f, 0.3f));
        foreach (var part in new[] { body, nose })
        {
            UnityEngine.Object.DestroyImmediate(part.GetComponent<Collider>());
            part.GetComponent<Renderer>().sharedMaterial = bodyMaterial;
            part.layer = MazeDemo.AgentBodyLayer;
        }

        var agent = agentObj.AddComponent<MazeAgent>();
        agent.Room = room;
        agent.MaxStep = 4000; // 物理ステップ 4000 回 = 80 秒で打ち切り(Python から max_steps で変えられる)

        var behavior = agentObj.GetComponent<BehaviorParameters>();
        behavior.BehaviorName = BehaviorName;
        behavior.BrainParameters.VectorObservationSize = agent.RayCount * 5 + 4;
        behavior.BrainParameters.ActionSpec = ActionSpec.MakeDiscrete(3, 3);

        // 5 物理ステップ(0.1 秒)に 1 回、方策に行動を決めさせる(間のステップは同じ行動を続ける)
        var requester = agentObj.AddComponent<DecisionRequester>();
        requester.DecisionPeriod = 5;
        requester.TakeActionsBetweenDecisions = true;

        // ---- 表示用のカメラ(学習中は MazeDemo が止める) ----
        var demo = new GameObject("Demo").AddComponent<MazeDemo>();
        demo.Agent = agent;
        demo.Room = room;

        demo.FirstPersonView = NewCamera("FirstPersonView");
        demo.FirstPersonView.fieldOfView = 75;
        demo.FirstPersonView.nearClipPlane = 0.05f;
        demo.FirstPersonView.cullingMask = ~((1 << MazeDemo.OverheadOnlyLayer) | (1 << MazeDemo.AgentBodyLayer));
        demo.FirstPersonView.rect = new Rect(0, 0, 0.5f, 1);
        demo.FirstPersonView.gameObject.AddComponent<AudioListener>();

        demo.OverheadView = NewCamera("OverheadView");
        demo.OverheadView.orthographic = true;
        demo.OverheadView.rect = new Rect(0.5f, 0, 0.5f, 1);
        demo.OverheadView.backgroundColor = new Color(0.1f, 0.1f, 0.12f);
        demo.OverheadView.farClipPlane = 60;

        var rayMaterial = new Material(Shader.Find("Sprites/Default"));
        AssetDatabase.CreateAsset(rayMaterial, ReplaceAsset($"{Dir}/Materials/RayLine.mat"));
        demo.RayMaterial = rayMaterial;

        // 場面を開いたときにも迷路が見えるよう、1 つ作っておく(実行の始めに作り直される)
        room.Generate(3_000_000, agent.DefaultSize);

        Directory.CreateDirectory(Path.GetDirectoryName(ScenePath));
        EditorSceneManager.SaveScene(scene, ScenePath);
        Debug.Log($"[MazeSceneBuilder] saved {ScenePath}");
    }

    /// <summary>方策の重みを Inference Engine の機能(ModelQuantizer)で量子化して、.sentis で保存する(exp00002 と同じ)。</summary>
    public static void Quantize()
    {
        var src = GetArg("-model");
        var type = (QuantizationType)Enum.Parse(typeof(QuantizationType), GetArg("-type"));
        var dst = GetArg("-out");
        AssetDatabase.ImportAsset(src);
        var asset = AssetDatabase.LoadAssetAtPath<ModelAsset>(src);
        if (asset == null) throw new ArgumentException($"model not found: {src}");
        var model = ModelLoader.Load(asset);
        ModelQuantizer.QuantizeWeights(type, ref model);
        ModelWriter.Save(dst, model);
        AssetDatabase.ImportAsset(dst);
        Debug.Log($"[MazeSceneBuilder] quantized {src} -> {dst} ({type})");
    }

    /// <summary>
    /// 方策を場面に割り当てる。-models "a=Assets/.../a.onnx,b=Assets/.../b.sentis" の順がページの一覧になり、
    /// 最初のものが起動時の方策になる。-labels "a;b" -details "x;y" で、画面の中のボタンの表示名と成績を決める。
    /// </summary>
    public static void AssignModels()
    {
        var pairs = GetArg("-models").Split(',').Select(p => p.Split('=')).ToArray();
        var scene = EditorSceneManager.OpenScene(ScenePath);
        var demo = UnityEngine.Object.FindFirstObjectByType<MazeDemo>();
        demo.ModelNames = pairs.Select(p => p[0]).ToArray();
        demo.ModelLabels = OptionalArg("-labels")?.Split(';') ?? new string[0];
        demo.ModelDetails = OptionalArg("-details")?.Split(';') ?? new string[0];
        demo.Models = pairs.Select(p =>
        {
            AssetDatabase.ImportAsset(p[1]);
            var model = AssetDatabase.LoadAssetAtPath<ModelAsset>(p[1]);
            if (model == null) throw new ArgumentException($"model not found: {p[1]}");
            return model;
        }).ToArray();
        EditorUtility.SetDirty(demo);
        EditorSceneManager.SaveScene(scene);
        Debug.Log($"[MazeSceneBuilder] assigned {string.Join(", ", demo.ModelNames)}");
    }

    static GameObject Wall(string name, Transform parent, Vector3 position, Vector3 scale, Material material)
    {
        var wall = Primitive(PrimitiveType.Cube, name, parent, position, scale);
        wall.GetComponent<Renderer>().sharedMaterial = material;
        return wall;
    }

    static GameObject Primitive(PrimitiveType type, string name, Transform parent, Vector3 position, Vector3 scale)
    {
        var obj = GameObject.CreatePrimitive(type);
        obj.name = name;
        obj.transform.SetParent(parent, false);
        obj.transform.localPosition = position;
        obj.transform.localScale = scale;
        return obj;
    }

    static Camera NewCamera(string name)
    {
        var camera = new GameObject(name).AddComponent<Camera>();
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(0.55f, 0.7f, 0.9f); // 空の色
        return camera;
    }

    static Material SaveMaterial(string name, Color color)
    {
        var material = new Material(Shader.Find("Standard")) { color = color };
        AssetDatabase.CreateAsset(material, ReplaceAsset($"{Dir}/Materials/{name}.mat"));
        return material;
    }

    /// <summary>保存先のフォルダを作り、前に作ったものがあれば消す(作り直すとき用)。</summary>
    static string ReplaceAsset(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        AssetDatabase.DeleteAsset(path);
        return path;
    }

    static string GetArg(string name) => OptionalArg(name) ?? throw new ArgumentException($"missing argument {name}");

    static string OptionalArg(string name)
    {
        var args = Environment.GetCommandLineArgs();
        var i = Array.IndexOf(args, name);
        return i < 0 || i + 1 >= args.Length ? null : args[i + 1];
    }
}
