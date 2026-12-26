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
/// exp00002 の場面(部屋・柱・的・エージェント・表示用のカメラ)をコードで作って保存する。
/// あわせて、学習した方策の量子化と、場面への方策の割り当てもここで行う。
///
/// バッチモードの -executeMethod で使う:
///   FpsSceneBuilder.Build                                   場面を作る
///   FpsSceneBuilder.Quantize -model 元 -type Uint8 -out 先   方策の重みを 8 ビット(または 16 ビット)にして .sentis で保存
///   FpsSceneBuilder.AssignModels -models 名前=パス,...       方策を場面に割り当てる(ページで選べる一覧になる)
/// AssignModels は -scene パス で、この場面を写した別の実験の場面(例: exp00003 の記憶の比較。同じ部屋で方策だけ違う)にも使える。
/// AssignModels の -frameStacks "1,4,1" で、方策ごとのカメラの画像を重ねる枚数を決める。
/// -labels "a;b;c" -details "x;y;z" で、画面の中のボタンに出す表示名と成績を決める。
/// </summary>
public static class FpsSceneBuilder
{
    const string Dir = "Assets/Experiments/exp00002_fps_targets";
    public const string ScenePath = Dir + "/Scenes/FpsTargets.unity";

    /// <summary>ML-Agents の Python 側で使う名前。</summary>
    public const string BehaviorName = "FpsShooter";

    /// <summary>撃った弾の線などの表示用の層。エージェントの目のカメラには映さない。</summary>
    const int FxLayer = 30;

    [MenuItem("RL Experiments/exp00002/Build Scene")]
    public static void Build()
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        // ---- 空と環境光: 空の画像(スカイボックス)は使わず、一様な色にする ----
        RenderSettings.skybox = null;
        RenderSettings.ambientMode = AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(0.45f, 0.45f, 0.5f);

        // ---- ライト ----
        var sun = new GameObject("Sun").AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.shadows = LightShadows.Soft;
        sun.transform.rotation = Quaternion.Euler(50, 30, 0);

        // ---- 部屋: 16 x 16 の床、高さ 3 の壁、柱 3 本 ----
        var room = new GameObject("Room").AddComponent<FpsRoom>();
        room.Sun = sun;
        var size = room.Size;
        var floor = Primitive(PrimitiveType.Plane, "Floor", room.transform, Vector3.zero, new Vector3(size / 10, 1, size / 10));
        room.Floor = floor.GetComponent<Renderer>();
        room.Floor.sharedMaterial = SaveMaterial("Floor", new Color(0.5f, 0.5f, 0.5f));

        var wallMaterial = SaveMaterial("Wall", new Color(0.7f, 0.7f, 0.75f));
        var h = 3f;
        var t = 0.4f;
        room.Walls = new[]
        {
            Primitive(PrimitiveType.Cube, "WallN", room.transform, new Vector3(0, h / 2, size / 2 + t / 2), new Vector3(size + 2 * t, h, t)),
            Primitive(PrimitiveType.Cube, "WallS", room.transform, new Vector3(0, h / 2, -size / 2 - t / 2), new Vector3(size + 2 * t, h, t)),
            Primitive(PrimitiveType.Cube, "WallE", room.transform, new Vector3(size / 2 + t / 2, h / 2, 0), new Vector3(t, h, size)),
            Primitive(PrimitiveType.Cube, "WallW", room.transform, new Vector3(-size / 2 - t / 2, h / 2, 0), new Vector3(t, h, size)),
        }.Select(w => { var r = w.GetComponent<Renderer>(); r.sharedMaterial = wallMaterial; return r; }).ToArray();

        var pillarMaterial = SaveMaterial("Pillar", new Color(0.4f, 0.4f, 0.45f));
        room.Pillars = Enumerable.Range(0, 3).Select(i =>
        {
            var p = Primitive(PrimitiveType.Cube, $"Pillar{i}", room.transform, new Vector3(-4 + 4 * i, 1.25f, 3), new Vector3(1, 2.5f, 1));
            p.GetComponent<Renderer>().sharedMaterial = pillarMaterial;
            return p.transform;
        }).ToArray();

        // ---- 的: 赤と白の同心円の板(直径 1 m)。当たり判定は半径 0.5 の球 ----
        var targetMaterial = SaveMaterial("Target", Color.white);
        targetMaterial.mainTexture = SaveBullseyeTexture();
        room.Targets = Enumerable.Range(0, 3).Select(i =>
        {
            var target = new GameObject($"Target{i}");
            target.transform.SetParent(room.transform, false);
            target.transform.localPosition = new Vector3(-3 + 3 * i, 1.5f, 6);
            target.AddComponent<SphereCollider>().radius = 0.5f;
            // 円柱を薄くつぶして、丸い面を前(z)に向けた板にする
            var disc = Primitive(PrimitiveType.Cylinder, "Disc", target.transform, Vector3.zero, new Vector3(1, 0.02f, 1));
            disc.transform.localRotation = Quaternion.Euler(90, 0, 0);
            UnityEngine.Object.DestroyImmediate(disc.GetComponent<Collider>());
            disc.GetComponent<Renderer>().sharedMaterial = targetMaterial;
            return target.AddComponent<FpsTarget>();
        }).ToArray();

        // ---- エージェント: 高さ 1.8 m の体と、目の高さ(床から 1.6 m)のカメラ ----
        var agentObj = new GameObject("Agent");
        agentObj.transform.position = new Vector3(0, 1, -4);
        var controller = agentObj.AddComponent<CharacterController>();
        controller.height = 1.8f;
        controller.radius = 0.4f;
        var body = Primitive(PrimitiveType.Capsule, "Body", agentObj.transform, Vector3.zero, new Vector3(0.8f, 0.9f, 0.8f));
        UnityEngine.Object.DestroyImmediate(body.GetComponent<Collider>());
        body.GetComponent<Renderer>().sharedMaterial = SaveMaterial("Body", new Color(0.2f, 0.45f, 0.95f));

        var eye = NewCamera("EyeCamera", agentObj.transform);
        eye.transform.localPosition = new Vector3(0, 0.6f, 0);
        eye.fieldOfView = 70;
        eye.nearClipPlane = 0.05f;
        eye.cullingMask = ~((1 << FpsDemo.MarkerLayer) | (1 << FxLayer));
        eye.enabled = false; // 画面には描かず、CameraSensor が観測のときだけ描く

        var agent = agentObj.AddComponent<FpsAgent>();
        agent.Room = room;
        agent.EyeCamera = eye;
        agent.MaxStep = 2500; // 物理ステップ 2500 回 = 50 秒で打ち切り

        var behavior = agentObj.GetComponent<BehaviorParameters>();
        behavior.BehaviorName = BehaviorName;
        behavior.BrainParameters.VectorObservationSize = 0;
        behavior.BrainParameters.ActionSpec = ActionSpec.MakeDiscrete(3, 3, 5, 2);

        var sensor = agentObj.AddComponent<CameraSensorComponent>();
        sensor.Camera = eye;
        sensor.SensorName = "EyeCamera";
        sensor.Width = 84;
        sensor.Height = 84;
        sensor.Grayscale = false;

        // 5 物理ステップ(0.1 秒)に 1 回、方策に行動を決めさせる(間のステップは同じ行動を続ける)
        var requester = agentObj.AddComponent<DecisionRequester>();
        requester.DecisionPeriod = 5;
        requester.TakeActionsBetweenDecisions = true;

        // ---- 表示用のカメラ(学習中は FpsDemo が止める) ----
        var demo = new GameObject("Demo").AddComponent<FpsDemo>();
        demo.Agent = agent;
        demo.Room = room;

        demo.FirstPersonView = NewCamera("FirstPersonView", null);
        demo.FirstPersonView.fieldOfView = 70;
        demo.FirstPersonView.nearClipPlane = 0.05f;
        demo.FirstPersonView.cullingMask = ~(1 << FpsDemo.MarkerLayer);
        demo.FirstPersonView.rect = new Rect(0, 0, 0.5f, 1);
        demo.FirstPersonView.gameObject.AddComponent<AudioListener>();

        demo.ObservationPreview = NewCamera("ObservationPreview", null);
        demo.ObservationPreview.fieldOfView = eye.fieldOfView;
        demo.ObservationPreview.nearClipPlane = eye.nearClipPlane;
        demo.ObservationPreview.cullingMask = eye.cullingMask;

        demo.OverheadView = NewCamera("OverheadView", null);
        demo.OverheadView.transform.position = new Vector3(0, 15, -14);
        demo.OverheadView.transform.rotation = Quaternion.Euler(48, 0, 0);
        demo.OverheadView.fieldOfView = 55;
        demo.OverheadView.cullingMask = ~(1 << FpsDemo.MarkerLayer);
        demo.OverheadView.rect = new Rect(0.5f, 0, 0.5f, 1);

        demo.MinimapView = NewCamera("MinimapView", null);
        demo.MinimapView.transform.position = new Vector3(0, 20, 0);
        demo.MinimapView.transform.rotation = Quaternion.Euler(90, 0, 0);
        demo.MinimapView.orthographic = true;
        demo.MinimapView.orthographicSize = size / 2 + 0.5f;
        demo.MinimapView.cullingMask = ~(1 << FxLayer);
        demo.MinimapView.depth = 2; // 俯瞰のカメラの上に重ねる
        demo.MinimapView.clearFlags = CameraClearFlags.SolidColor;
        demo.MinimapView.backgroundColor = new Color(0.1f, 0.1f, 0.12f);
        demo.MinimapView.gameObject.AddComponent<MinimapRect>();

        // ミニマップの目印: 自分(青い円と、向いている方向の視野の三角形)、的(赤い円)
        var markerMaterial = SaveMaterial("Marker", new Color(0.2f, 0.6f, 1f));
        var agentMarker = Marker(PrimitiveType.Cylinder, "AgentMarker", new Vector3(0.9f, 0.05f, 0.9f), markerMaterial);
        var cone = new GameObject("ViewCone", typeof(MeshFilter), typeof(MeshRenderer));
        cone.layer = FpsDemo.MarkerLayer;
        cone.transform.SetParent(agentMarker, false);
        cone.GetComponent<MeshFilter>().sharedMesh = SaveViewConeMesh(eye.fieldOfView, 5f);
        var coneRenderer = cone.GetComponent<MeshRenderer>();
        coneRenderer.sharedMaterial = SaveMaterial("ViewCone", new Color(1f, 0.95f, 0.5f));
        coneRenderer.shadowCastingMode = ShadowCastingMode.Off;
        cone.transform.localScale = new Vector3(1 / 0.9f, 1, 1 / 0.9f); // 親の縮尺を打ち消して実寸にする
        demo.AgentMarker = agentMarker;
        var targetMarkerMaterial = SaveMaterial("TargetMarker", new Color(1f, 0.2f, 0.2f));
        demo.TargetMarkers = room.Targets.Select((_, i) =>
            Marker(PrimitiveType.Cylinder, $"TargetMarker{i}", new Vector3(0.8f, 0.05f, 0.8f), targetMarkerMaterial)).ToArray();

        // 撃った弾の線
        var shot = new GameObject("ShotLine").AddComponent<LineRenderer>();
        shot.gameObject.layer = FxLayer;
        shot.positionCount = 2;
        shot.startWidth = shot.endWidth = 0.04f;
        shot.sharedMaterial = new Material(Shader.Find("Sprites/Default"));
        AssetDatabase.CreateAsset(shot.sharedMaterial, ReplaceAsset($"{Dir}/Materials/ShotLine.mat"));
        shot.shadowCastingMode = ShadowCastingMode.Off;
        shot.enabled = false;
        demo.ShotLine = shot;

        demo.Models = new ModelAsset[0];
        demo.ModelNames = new string[0];

        Directory.CreateDirectory(Path.GetDirectoryName(ScenePath));
        EditorSceneManager.SaveScene(scene, ScenePath);
        EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
        Debug.Log($"[FpsSceneBuilder] saved {ScenePath}");
    }

    /// <summary>
    /// 方策の重みを Inference Engine の機能(ModelQuantizer)で量子化して、.sentis で保存する。
    ///
    /// Inference Engine は ONNX の量子化の形式(DequantizeLinear など)を読めないので、ONNX のまま量子化はできない。
    /// 量子化されるのは畳み込み・全結合・行列の掛け算・Gather の重み。Uint8 は重みのテンソルごとに
    /// 最小〜最大を 0〜255 に割り当て、推論のときに fp32 に戻して計算する(計算そのものは fp32)。
    /// </summary>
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
        Debug.Log($"[FpsSceneBuilder] quantized {src} -> {dst} ({type})");
    }

    /// <summary>
    /// 方策を場面に割り当てる。-models "fp32=Assets/.../a.onnx,uint8=Assets/.../b.sentis" の順がページの一覧になり、
    /// 最初のものが起動時の方策になる。
    /// </summary>
    public static void AssignModels()
    {
        var pairs = GetArg("-models").Split(',').Select(p => p.Split('=')).ToArray();
        var scene = EditorSceneManager.OpenScene(OptionalArg("-scene") ?? ScenePath);
        var demo = UnityEngine.Object.FindFirstObjectByType<FpsDemo>();
        demo.ModelNames = pairs.Select(p => p[0]).ToArray();
        // 方策ごとのカメラの画像を重ねる枚数(-frameStacks "1,4,1"、-models と同じ順)。省略すると全部 1 枚
        var stacks = OptionalArg("-frameStacks");
        demo.ModelFrameStacks = stacks == null ? new int[0] : stacks.Split(',').Select(int.Parse).ToArray();
        // 画面の中のボタンに出す表示名と成績(-labels "a;b;c" -details "x;y;z"、-models と同じ順。説明に , を使えるよう ; で区切る)
        demo.ModelLabels = OptionalArg("-labels")?.Split(';') ?? new string[0];
        demo.ModelDetails = OptionalArg("-details")?.Split(';') ?? new string[0];
        demo.Models = pairs.Select(p =>
        {
            AssetDatabase.ImportAsset(p[1]);
            var model = AssetDatabase.LoadAssetAtPath<ModelAsset>(p[1]);
            if (model == null) throw new ArgumentException($"model not found: {p[1]}");
            return model;
        }).ToArray();
        // 学習のときは Python がつながるので BehaviorType は Default のまま(ビルドに入れたモデルは FpsDemo が使う)
        EditorUtility.SetDirty(demo);
        EditorSceneManager.SaveScene(scene);
        Debug.Log($"[FpsSceneBuilder] assigned {string.Join(", ", demo.ModelNames)}");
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

    static Transform Marker(PrimitiveType type, string name, Vector3 scale, Material material)
    {
        var obj = Primitive(type, name, null, new Vector3(0, -50, 0), scale);
        obj.layer = FpsDemo.MarkerLayer;
        UnityEngine.Object.DestroyImmediate(obj.GetComponent<Collider>()); // 撃つ判定・置き場所の判定に入れない
        var renderer = obj.GetComponent<Renderer>();
        renderer.sharedMaterial = material;
        renderer.shadowCastingMode = ShadowCastingMode.Off; // 部屋の床に影を落とさない(エージェントの画像に入る)
        return obj.transform;
    }

    static Camera NewCamera(string name, Transform parent)
    {
        var camera = new GameObject(name).AddComponent<Camera>();
        camera.transform.SetParent(parent, false);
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

    /// <summary>赤と白の同心円(5 本の輪)の画像を作って保存する。</summary>
    static Texture2D SaveBullseyeTexture()
    {
        const int n = 128;
        var tex = new Texture2D(n, n, TextureFormat.RGB24, false);
        for (var y = 0; y < n; y++)
        for (var x = 0; x < n; x++)
        {
            var r = Mathf.Sqrt(Mathf.Pow(x + 0.5f - n / 2f, 2) + Mathf.Pow(y + 0.5f - n / 2f, 2)) / (n / 2f);
            var ring = Mathf.Min(4, Mathf.FloorToInt(r * 5));
            tex.SetPixel(x, y, ring % 2 == 0 ? new Color(0.85f, 0.1f, 0.1f) : Color.white);
        }
        var path = ReplaceAsset($"{Dir}/Textures/Bullseye.png");
        File.WriteAllBytes(path, tex.EncodeToPNG());
        AssetDatabase.ImportAsset(path);
        return AssetDatabase.LoadAssetAtPath<Texture2D>(path);
    }

    /// <summary>ミニマップに出す視野の三角形(上から見た、目のカメラの左右の見える範囲)。</summary>
    static Mesh SaveViewConeMesh(float verticalFov, float length)
    {
        // 横の視野角は縦の視野角と画像の縦横比(84 x 84 なので 1)で決まる
        var half = verticalFov / 2 * Mathf.Deg2Rad;
        var mesh = new Mesh
        {
            vertices = new[]
            {
                Vector3.zero,
                new Vector3(-Mathf.Tan(half) * length, 0, length),
                new Vector3(Mathf.Tan(half) * length, 0, length),
            },
            triangles = new[] { 0, 1, 2, 0, 2, 1 }, // 表と裏の両方を張って、向きによらず見えるようにする
        };
        mesh.RecalculateNormals();
        var path = ReplaceAsset($"{Dir}/Meshes/ViewCone.asset");
        AssetDatabase.CreateAsset(mesh, path);
        return mesh;
    }

    /// <summary>保存先のフォルダを作り、前に作ったものがあれば消す(作り直すとき用)。</summary>
    static string ReplaceAsset(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        AssetDatabase.DeleteAsset(path);
        return path;
    }

    static string GetArg(string name) => OptionalArg(name) ?? throw new ArgumentException($"missing argument {name}");

    /// <summary>起動の引数 name の次の値。なければ null。</summary>
    static string OptionalArg(string name)
    {
        var args = Environment.GetCommandLineArgs();
        var i = Array.IndexOf(args, name);
        return i < 0 || i + 1 >= args.Length ? null : args[i + 1];
    }
}
