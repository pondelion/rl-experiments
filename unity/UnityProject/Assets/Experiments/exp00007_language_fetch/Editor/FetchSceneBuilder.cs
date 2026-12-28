using System;
using System.IO;
using System.Linq;
using Unity.InferenceEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Sensors;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// exp00007 の場面を作る・モデルを量子化する(エディタのバッチモードから呼ぶ)。
///
///   FetchSceneBuilder.Build: 場面を作り直して保存する
///   FetchSceneBuilder.Quantize -model 元の ONNX -type Uint8 -out 保存先.sentis
///   FetchSceneBuilder.AssignModels -models 名前=パス,... [-labels 表示名;...] [-minilm MiniLM のモデルのパス]
/// </summary>
public static class FetchSceneBuilder
{
    const string Dir = "Assets/Experiments/exp00007_language_fetch";
    public const string ScenePath = Dir + "/Scenes/LanguageFetch.unity";
    public const string BehaviorName = "Fetch", EmbedBehaviorName = "FetchEmbed";
    public const int EmbedDim = 384;  // all-MiniLM-L6-v2
    public const int ImageSize = 64;

    [MenuItem("RL Experiments/exp00007/Build Scene")]
    public static void Build()
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        RenderSettings.skybox = null;
        RenderSettings.ambientMode = AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(0.45f, 0.45f, 0.45f);
        var sun = new GameObject("Sun").AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.intensity = 0.5f;
        sun.shadows = LightShadows.None;
        sun.transform.rotation = Quaternion.Euler(60, -30, 0);

        var gray = SaveMaterial("Surface", Color.white);  // 色は部屋ごとに MaterialPropertyBlock で変える
        var roomObj = new GameObject("Room0");
        var room = roomObj.AddComponent<FetchRoom>();

        room.Floor = MakeBox("Floor", roomObj.transform, new Vector3(0, -0.05f, 0), new Vector3(FetchRoom.Size, 0.1f, FetchRoom.Size), gray, true);
        var half = FetchRoom.Size / 2;
        var h = FetchRoom.WallHeight;
        room.Walls = new[]
        {
            MakeBox("WallN", roomObj.transform, new Vector3(0, h / 2, half + 0.05f), new Vector3(FetchRoom.Size + 0.2f, h, 0.1f), gray, true),
            MakeBox("WallS", roomObj.transform, new Vector3(0, h / 2, -half - 0.05f), new Vector3(FetchRoom.Size + 0.2f, h, 0.1f), gray, true),
            MakeBox("WallE", roomObj.transform, new Vector3(half + 0.05f, h / 2, 0), new Vector3(0.1f, h, FetchRoom.Size), gray, true),
            MakeBox("WallW", roomObj.transform, new Vector3(-half - 0.05f, h / 2, 0), new Vector3(0.1f, h, FetchRoom.Size), gray, true),
        };
        room.Pads = new[]
        {
            MakeBox("Pad0", roomObj.transform, Vector3.zero, new Vector3(FetchRoom.PadSize, 0.02f, FetchRoom.PadSize), gray, false),
            MakeBox("Pad1", roomObj.transform, Vector3.zero, new Vector3(FetchRoom.PadSize, 0.02f, FetchRoom.PadSize), gray, false),
        };

        // 形のメッシュは Unity の基本の形から取る(cylinder のメッシュは高さ 2 なので、大きさの y を半分にする)
        room.ShapeMeshes = new[] { PrimitiveMesh(PrimitiveType.Cube), PrimitiveMesh(PrimitiveType.Sphere), PrimitiveMesh(PrimitiveType.Cylinder) };
        room.ShapeScales = new[] { Vector3.one * 0.4f, Vector3.one * 0.45f, new Vector3(0.36f, 0.22f, 0.36f) };
        room.Objects = new Transform[3];
        for (var i = 0; i < 3; i++)
        {
            var obj = GameObject.CreatePrimitive(PrimitiveType.Cube);
            obj.name = $"Object{i}";
            obj.transform.SetParent(roomObj.transform, false);
            obj.GetComponent<MeshRenderer>().sharedMaterial = gray;
            room.Objects[i] = obj.transform;
        }

        var lightObj = new GameObject("RoomLight");
        lightObj.transform.SetParent(roomObj.transform, false);
        lightObj.transform.localPosition = new Vector3(0, 4f, 0);
        room.RoomLight = lightObj.AddComponent<Light>();
        room.RoomLight.type = LightType.Point;
        room.RoomLight.range = 12f;
        room.RoomLight.shadows = LightShadows.None;
        room.RoomLight.renderMode = LightRenderMode.ForcePixel;

        var cartMaterial = SaveMaterial("Cart", new Color(0.92f, 0.92f, 0.95f));
        var noseMaterial = SaveMaterial("Nose", new Color(0.15f, 0.15f, 0.15f));
        var tokenCart = MakeAgent("Cart", BehaviorName, 1 + FetchAgent.MaxTokens, roomObj.transform, room, cartMaterial, noseMaterial);
        // 文の埋め込みの方策のデモ用の台車(数値の観測の数が違うので別の台車にする)。学習では使わない(止めたまま)
        var embedCart = MakeAgent("EmbedCart", EmbedBehaviorName, 1 + EmbedDim, roomObj.transform, room, cartMaterial, noseMaterial);
        embedCart.gameObject.SetActive(false);

        // デモ: 追うカメラ、真上のカメラ(右上)、方策が見ている画像の表示用のカメラ
        var follow = new GameObject("Follow").AddComponent<Camera>();
        follow.transform.position = new Vector3(0, 6, -6);
        follow.clearFlags = CameraClearFlags.SolidColor;
        follow.backgroundColor = new Color(0.1f, 0.1f, 0.12f);
        follow.fieldOfView = 60;
        var overview = new GameObject("Overview").AddComponent<Camera>();
        overview.transform.position = new Vector3(0, 12, 0);
        overview.transform.rotation = Quaternion.Euler(90, 0, 0);
        overview.orthographic = true;
        overview.orthographicSize = FetchRoom.Size / 2 + 0.3f;
        overview.rect = new Rect(0.74f, 0.6f, 0.25f, 0.38f);
        overview.depth = 1;
        overview.clearFlags = CameraClearFlags.SolidColor;
        overview.backgroundColor = Color.black;
        var agentView = new GameObject("AgentView").AddComponent<Camera>();
        agentView.nearClipPlane = 0.05f;
        agentView.clearFlags = CameraClearFlags.SolidColor;
        agentView.backgroundColor = Color.black;
        var demo = new GameObject("Demo").AddComponent<FetchDemo>();
        demo.Room = room;
        demo.TokenCart = tokenCart;
        demo.EmbedCart = embedCart;
        demo.Follow = follow;
        demo.Overview = overview;
        demo.AgentView = agentView;

        var training = new GameObject("Training").AddComponent<FetchTraining>();
        training.Template = roomObj;

        Directory.CreateDirectory(Path.GetDirectoryName(ScenePath));
        EditorSceneManager.SaveScene(scene, ScenePath);
        Debug.Log($"[FetchSceneBuilder] saved {ScenePath}");
    }

    static FetchAgent MakeAgent(string name, string behaviorName, int vectorSize, Transform parent, FetchRoom room,
                                Material body, Material nose)
    {
        var obj = new GameObject(name);
        obj.transform.SetParent(parent, false);
        var shape = GameObject.CreatePrimitive(PrimitiveType.Cube);
        shape.name = "Body";
        UnityEngine.Object.DestroyImmediate(shape.GetComponent<Collider>());
        shape.transform.SetParent(obj.transform, false);
        shape.transform.localScale = new Vector3(0.6f, 0.3f, 0.7f);
        shape.transform.localPosition = new Vector3(0, -0.05f, 0);
        shape.GetComponent<MeshRenderer>().sharedMaterial = body;
        var front = GameObject.CreatePrimitive(PrimitiveType.Cube);
        front.name = "Nose";
        UnityEngine.Object.DestroyImmediate(front.GetComponent<Collider>());
        front.transform.SetParent(obj.transform, false);
        front.transform.localScale = new Vector3(0.5f, 0.1f, 0.1f);
        front.transform.localPosition = new Vector3(0, 0.05f, 0.33f);
        front.GetComponent<MeshRenderer>().sharedMaterial = nose;

        var collider = obj.AddComponent<BoxCollider>();
        collider.size = new Vector3(0.6f, 0.3f, 0.7f);
        collider.center = new Vector3(0, -0.05f, 0);
        var rb = obj.AddComponent<Rigidbody>();
        rb.useGravity = false;
        rb.constraints = RigidbodyConstraints.FreezePositionY | RigidbodyConstraints.FreezeRotationX | RigidbodyConstraints.FreezeRotationZ;
        rb.collisionDetectionMode = CollisionDetectionMode.ContinuousSpeculative;
        rb.interpolation = RigidbodyInterpolation.Interpolate;

        var agent = obj.AddComponent<FetchAgent>();
        agent.Room = room;
        var behavior = obj.GetComponent<BehaviorParameters>();
        behavior.BehaviorName = behaviorName;
        behavior.BrainParameters.VectorObservationSize = vectorSize;
        behavior.BrainParameters.ActionSpec = ActionSpec.MakeDiscrete(6);
        behavior.DeterministicInference = true;
        var requester = obj.AddComponent<DecisionRequester>();
        requester.DecisionPeriod = 10;  // デモ: 物理 0.02 秒 × 10 = 0.2 秒ごと(学習では FetchTraining が 1 にして自分で数える)
        // 判断の間は OnActionReceived を呼ばない(呼ぶと、判断の回数・つかむ / 放すが物理 1 歩ごとに数えられ、学習と
        // 合わなくなる)。判断の間の台車の動きは、最後の行動を PhysicsTick が使い続ける
        requester.TakeActionsBetweenDecisions = false;

        var camera = new GameObject("FrontCamera").AddComponent<Camera>();
        camera.transform.SetParent(obj.transform, false);
        camera.transform.localPosition = new Vector3(0, 0.45f, 0.2f);
        camera.transform.localRotation = Quaternion.Euler(20, 0, 0);
        camera.fieldOfView = 90;
        camera.nearClipPlane = 0.05f;
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = Color.black;
        camera.enabled = false;
        var sensor = obj.AddComponent<CameraSensorComponent>();
        sensor.Camera = camera;
        sensor.SensorName = "FrontCamera";  // 名前の順で数値の観測(VectorSensor)より先に並ぶ
        sensor.Width = ImageSize;
        sensor.Height = ImageSize;
        sensor.Grayscale = false;
        sensor.CompressionType = SensorCompressionType.None;
        return agent;
    }

    static Renderer MakeBox(string name, Transform parent, Vector3 position, Vector3 scale, Material material, bool collider)
    {
        var box = GameObject.CreatePrimitive(PrimitiveType.Cube);
        box.name = name;
        if (!collider) UnityEngine.Object.DestroyImmediate(box.GetComponent<Collider>());
        box.transform.SetParent(parent, false);
        box.transform.localPosition = position;
        box.transform.localScale = scale;
        var renderer = box.GetComponent<MeshRenderer>();
        renderer.sharedMaterial = material;
        return renderer;
    }

    static Mesh PrimitiveMesh(PrimitiveType type)
    {
        var temp = GameObject.CreatePrimitive(type);
        var mesh = temp.GetComponent<MeshFilter>().sharedMesh;
        UnityEngine.Object.DestroyImmediate(temp);
        return mesh;
    }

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
        Debug.Log($"[FetchSceneBuilder] quantized {src} -> {dst} ({type})");
    }

    public static void AssignModels()
    {
        var pairs = GetArg("-models").Split(',').Select(p => p.Split('=')).ToArray();
        var scene = EditorSceneManager.OpenScene(ScenePath);
        var demo = UnityEngine.Object.FindFirstObjectByType<FetchDemo>();
        demo.ModelNames = pairs.Select(p => p[0]).ToArray();
        demo.ModelLabels = OptionalArg("-labels")?.Split(';') ?? new string[0];
        demo.Models = pairs.Select(p => LoadModel(p[1])).ToArray();
        demo.MiniLM = LoadModel(OptionalArg("-minilm") ?? Dir + "/Models/minilm_uint8.sentis");
        AssetDatabase.ImportAsset(Dir + "/Models/minilm_vocab.txt");
        demo.MiniLMVocab = AssetDatabase.LoadAssetAtPath<TextAsset>(Dir + "/Models/minilm_vocab.txt");
        EditorUtility.SetDirty(demo);
        EditorSceneManager.SaveScene(scene);
        Debug.Log($"[FetchSceneBuilder] assigned {string.Join(", ", demo.ModelNames)}, MiniLM {demo.MiniLM.name}");
    }

    /// <summary>
    /// Unity の中の MiniLM(MiniLMEncoder)で文を埋め込みにし、JSON に書く(Python の埋め込みと比べる用)。
    /// -model モデルのパス -texts 1 行 1 文のファイル -out 保存先.json
    /// </summary>
    public static void EncodeTexts()
    {
        var model = LoadModel(GetArg("-model"));
        AssetDatabase.ImportAsset(Dir + "/Models/minilm_vocab.txt");
        var vocab = AssetDatabase.LoadAssetAtPath<TextAsset>(Dir + "/Models/minilm_vocab.txt");
        var texts = File.ReadAllLines(GetArg("-texts")).Where(t => t.Length > 0).ToArray();
        using var encoder = new MiniLMEncoder(model, vocab);
        var watch = System.Diagnostics.Stopwatch.StartNew();
        var rows = texts.Select(t =>
            "{\"ids\": [" + string.Join(",", encoder.Tokenize(t).ids) + "], \"embedding\": [" +
            string.Join(",", encoder.Encode(t).Select(v => v.ToString("R", System.Globalization.CultureInfo.InvariantCulture))) + "]}").ToArray();
        File.WriteAllText(GetArg("-out"), "[" + string.Join(",\n", rows) + "]");
        Debug.Log($"[FetchSceneBuilder] encoded {texts.Length} texts in {watch.ElapsedMilliseconds} ms");
    }

    /// <summary>
    /// 評価の配置(FetchData)で、目標の物と目標の台・台車と目標の物の中心の距離を書き出す(カリキュラムの上限との比較用)。
    /// -out 保存先.csv
    /// </summary>
    public static void LayoutDistances()
    {
        EditorSceneManager.OpenScene(ScenePath);
        var room = UnityEngine.Object.FindFirstObjectByType<FetchRoom>();
        var lines = new System.Collections.Generic.List<string> { "split,seed,object_pad,cart_object" };
        for (var s = 0; s < FetchData.Splits.Length; s++)
            for (var k = 0; k < FetchData.EpisodesPerSplit; k++)
            {
                var i = (s * FetchData.EpisodesPerSplit + k) * 5;
                var episode = new FetchEpisode
                {
                    Seed = FetchData.Episodes[i], TargetColor = FetchData.Episodes[i + 1], TargetShape = FetchData.Episodes[i + 2],
                    PadColor = FetchData.Episodes[i + 3], Look = FetchData.Episodes[i + 4], Tokens = new int[FetchAgent.MaxTokens],
                };
                var (cart, _) = room.Setup(episode);
                Vector2 Flat(Vector3 v) => new Vector2(v.x, v.z);
                var target = Flat(room.Objects[room.TargetObject].localPosition);
                var pad = Flat(room.Pads[room.TargetPad].transform.localPosition);
                lines.Add(string.Format(System.Globalization.CultureInfo.InvariantCulture, "{0},{1},{2:F3},{3:F3}",
                    FetchData.Splits[s], episode.Seed, Vector2.Distance(target, pad), Vector2.Distance(Flat(cart), target)));
            }
        File.WriteAllLines(GetArg("-out"), lines);
        Debug.Log($"[FetchSceneBuilder] wrote {lines.Count - 1} layouts");
    }

    /// <summary>
    /// 学習の配置(配置の番号 0〜count−1、カリキュラムの距離の上限 reach cm)で、目標の物が台車にいちばん近い物か、
    /// 目標の台が目標の物にいちばん近い台かの割合を書く(指示を読まずに「近い物を近い台へ」で解けるかの確認)。
    /// -reaches 30,60,... -count 数 -out 保存先.csv
    /// </summary>
    public static void NearestStats()
    {
        EditorSceneManager.OpenScene(ScenePath);
        var room = UnityEngine.Object.FindFirstObjectByType<FetchRoom>();
        var count = int.Parse(GetArg("-count"));
        var lines = new System.Collections.Generic.List<string> { "reach,target_nearest_to_cart,pad_nearest_to_target,both" };
        Vector2 Flat(Vector3 v) => new Vector2(v.x, v.z);
        foreach (var reach in GetArg("-reaches").Split(',').Select(int.Parse))
        {
            int a = 0, b = 0, both = 0;
            for (var seed = 0; seed < count; seed++)
            {
                var rng = new System.Random(seed + 7);
                var episode = new FetchEpisode
                {
                    Seed = seed, TargetColor = rng.Next(4), TargetShape = rng.Next(3), PadColor = rng.Next(4), Look = 0,
                    Reach = reach, Tokens = new int[FetchAgent.MaxTokens],
                };
                var (cart, _) = room.Setup(episode);
                var c = Flat(cart);
                var target = Flat(room.Objects[room.TargetObject].localPosition);
                var nearestObject = Enumerable.Range(0, 3).OrderBy(i => Vector2.Distance(c, Flat(room.Objects[i].localPosition))).First();
                var nearestPad = Enumerable.Range(0, 2).OrderBy(i => Vector2.Distance(target, Flat(room.Pads[i].transform.localPosition))).First();
                var x = nearestObject == room.TargetObject;
                var y = nearestPad == room.TargetPad;
                a += x ? 1 : 0;
                b += y ? 1 : 0;
                both += x && y ? 1 : 0;
            }
            lines.Add(string.Format(System.Globalization.CultureInfo.InvariantCulture, "{0},{1:F3},{2:F3},{3:F3}",
                reach, a / (float)count, b / (float)count, both / (float)count));
        }
        File.WriteAllLines(GetArg("-out"), lines);
        Debug.Log($"[FetchSceneBuilder] nearest stats written");
    }

    static ModelAsset LoadModel(string path)
    {
        AssetDatabase.ImportAsset(path);
        return AssetDatabase.LoadAssetAtPath<ModelAsset>(path) ?? throw new ArgumentException($"model not found: {path}");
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

    static string OptionalArg(string name)
    {
        var args = Environment.GetCommandLineArgs();
        var i = Array.IndexOf(args, name);
        return i < 0 || i + 1 >= args.Length ? null : args[i + 1];
    }

    static string GetArg(string name)
    {
        var args = Environment.GetCommandLineArgs();
        var i = Array.IndexOf(args, name);
        return i < 0 || i + 1 >= args.Length ? throw new ArgumentException($"missing argument {name}") : args[i + 1];
    }
}
