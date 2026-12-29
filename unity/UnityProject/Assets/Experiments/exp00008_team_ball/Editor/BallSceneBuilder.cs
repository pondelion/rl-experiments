using System;
using System.Collections.Generic;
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
/// exp00008 の場面を作る(エディタのバッチモードから呼ぶ)。
///
///   BallSceneBuilder.Build: 場面を作り直して保存する
///   BallSceneBuilder.Quantize -model 元の ONNX -type Uint8 -out 保存先.sentis
///   BallSceneBuilder.AssignModels -models 名前=パス,... [-labels 表示名;...]
/// </summary>
public static class BallSceneBuilder
{
    const string Dir = "Assets/Experiments/exp00008_team_ball";
    public const string ScenePath = Dir + "/Scenes/TeamBall.unity";
    // 条件 5(参考): 光線の代わりにカメラの画像を観測にする場面。Build -camera で作る
    public const string CameraScenePath = Dir + "/Scenes/TeamBallCamera.unity";
    public const int ImageSize = 64;
    static bool useCamera;
    public const string Behavior = "TeamBall";

    // 光線が当たった物の種類のタグ。チームから見た向きで並べるため、ゴールは場の東西(+x・−x)で分ける
    const string BallTag = "TBBall", WallTag = "TBWall", BlueTag = "TBBlue", OrangeTag = "TBOrange";
    const string EastGoalTag = "TBGoalEast", WestGoalTag = "TBGoalWest";

    [MenuItem("RL Experiments/exp00008/Build Scene")]
    public static void Build()
    {
        useCamera = Environment.GetCommandLineArgs().Contains("-camera");
        foreach (var tag in new[] { BallTag, WallTag, BlueTag, OrangeTag, EastGoalTag, WestGoalTag }) EnsureTag(tag);

        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        RenderSettings.skybox = null;
        RenderSettings.ambientMode = AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(0.55f, 0.55f, 0.6f);
        var sun = new GameObject("Sun").AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.intensity = 1.0f;
        sun.shadows = LightShadows.Soft;
        sun.transform.rotation = Quaternion.Euler(55, -30, 0);

        var arena = MakeArena();

        var training = new GameObject("Training").AddComponent<BallTraining>();
        training.Template = arena;

        var view = new GameObject("View").AddComponent<Camera>();
        view.clearFlags = CameraClearFlags.SolidColor;
        view.backgroundColor = new Color(0.16f, 0.18f, 0.22f);
        view.fieldOfView = 50;
        view.transform.position = new Vector3(0, 22f, -19f);
        view.transform.rotation = Quaternion.Euler(50, 0, 0);
        view.gameObject.AddComponent<AudioListener>();

        var demo = new GameObject("Demo").AddComponent<BallDemo>();
        demo.Arena = arena;

        var path = useCamera ? CameraScenePath : ScenePath;
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        EditorSceneManager.SaveScene(scene, path);
        Debug.Log($"[BallSceneBuilder] saved {path}");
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
        Debug.Log($"[BallSceneBuilder] quantized {src} -> {dst} ({type})");
    }

    public static void AssignModels()
    {
        var pairs = GetArg("-models").Split(',').Select(p => p.Split('=')).ToArray();
        var scene = EditorSceneManager.OpenScene(ScenePath);
        var demo = UnityEngine.Object.FindFirstObjectByType<BallDemo>();
        demo.ModelNames = pairs.Select(p => p[0]).ToArray();
        demo.ModelLabels = OptionalArg("-labels")?.Split(';') ?? new string[0];
        demo.Models = pairs.Select(p =>
        {
            AssetDatabase.ImportAsset(p[1]);
            return AssetDatabase.LoadAssetAtPath<ModelAsset>(p[1]) ?? throw new ArgumentException($"model not found: {p[1]}");
        }).ToArray();
        EditorUtility.SetDirty(demo);
        EditorSceneManager.SaveScene(scene);
        Debug.Log($"[BallSceneBuilder] assigned {string.Join(", ", demo.ModelNames)}");
    }

    static string GetArg(string name) => OptionalArg(name) ?? throw new ArgumentException($"missing argument {name}");

    static string OptionalArg(string name)
    {
        var args = Environment.GetCommandLineArgs();
        var i = Array.IndexOf(args, name);
        return i < 0 || i + 1 >= args.Length ? null : args[i + 1];
    }

    static BallArena MakeArena()
    {
        var root = new GameObject("Arena0");
        var arena = root.AddComponent<BallArena>();
        float L = BallArena.HalfLength, W = BallArena.HalfWidth, G = BallArena.GoalHalfWidth, D = BallArena.GoalDepth;
        const float wallH = 1f, wallT = 0.3f;

        var floorMat = SaveMaterial("Floor", new Color(0.3f, 0.55f, 0.32f));
        var wallMat = SaveMaterial("Wall", new Color(0.75f, 0.75f, 0.78f));
        var blueMat = SaveMaterial("Blue", new Color(0.2f, 0.45f, 0.95f));
        var orangeMat = SaveMaterial("Orange", new Color(0.98f, 0.55f, 0.15f));
        var ballMat = SaveMaterial("Ball", new Color(0.95f, 0.95f, 0.95f));
        var lineMat = SaveMaterial("Line", new Color(0.85f, 0.92f, 0.85f));
        var wallPhysics = new PhysicsMaterial("WallPhysics") { bounciness = 0.5f, dynamicFriction = 0f, staticFriction = 0f,
            bounceCombine = PhysicsMaterialCombine.Maximum, frictionCombine = PhysicsMaterialCombine.Minimum };
        var ballPhysics = new PhysicsMaterial("BallPhysics") { bounciness = 0.6f, dynamicFriction = 0.2f, staticFriction = 0.2f,
            bounceCombine = PhysicsMaterialCombine.Maximum };
        SaveAsset(wallPhysics, "WallPhysics.asset");
        SaveAsset(ballPhysics, "BallPhysics.asset");

        // 床(ゴールの奥まで)と中央の線
        Box("Floor", root.transform, new Vector3(0, -0.05f, 0), new Vector3(2 * (L + D), 0.1f, 2 * W), floorMat, null, null);
        var line = Box("CenterLine", root.transform, new Vector3(0, 0.002f, 0), new Vector3(0.08f, 0.001f, 2 * W), lineMat, null, null);
        UnityEngine.Object.DestroyImmediate(line.GetComponent<Collider>());

        // 長い辺の壁、短い辺の壁(ゴールの口の両側)、ゴールの箱(奥と横。チームの色。光線ではゴールとして見える)
        foreach (var s in new[] { 1f, -1f })
            Box("SideWall", root.transform, new Vector3(0, wallH / 2, s * (W + wallT / 2)), new Vector3(2 * (L + D) + 2 * wallT, wallH, wallT), wallMat, wallPhysics, WallTag);
        foreach (var x in new[] { 1f, -1f })
        {
            var tag = x > 0 ? EastGoalTag : WestGoalTag;
            var goalMat = x > 0 ? orangeMat : blueMat;  // 東(+x)は橙のゴール(青が攻める)、西は青のゴール
            var len = W - G;
            foreach (var s in new[] { 1f, -1f })
            {
                Box("EndWall", root.transform, new Vector3(x * (L + wallT / 2), wallH / 2, s * (G + len / 2)), new Vector3(wallT, wallH, len), wallMat, wallPhysics, WallTag);
                Box("GoalSide", root.transform, new Vector3(x * (L + D / 2), wallH / 2, s * (G + wallT / 2)), new Vector3(D, wallH, wallT), goalMat, wallPhysics, tag);
                // ゴールの箱の外側(床の端までの隙間)を埋める壁
                Box("Corner", root.transform, new Vector3(x * (L + D / 2 + wallT / 2), wallH / 2, s * (G + wallT + (len - wallT) / 2)), new Vector3(D - wallT, wallH, len - wallT), wallMat, wallPhysics, WallTag);
            }
            // 四隅の斜めの壁: 内側の面が (x·(L−C), ±W) と (x·L, ±(W−C)) を結ぶ線になるよう、45° 回した板を置く
            foreach (var s in new[] { 1f, -1f })
            {
                float C = BallArena.CornerCut;
                var inner = new Vector3(x * (L - C / 2), 0, s * (W - C / 2));   // 内側の面の中点
                var outward = new Vector3(x, 0, s).normalized;                   // 隅の向き(場の外向き)
                var cut = Box("CornerCut", root.transform, inner + outward * (wallT / 2) + Vector3.up * (wallH / 2),
                    new Vector3(C * Mathf.Sqrt(2f) + 2 * wallT, wallH, wallT), wallMat, wallPhysics, WallTag);
                cut.transform.localRotation = Quaternion.Euler(0, x * s > 0 ? 45f : -45f, 0);
            }
            Box("GoalBack", root.transform, new Vector3(x * (L + D + wallT / 2), wallH / 2, 0), new Vector3(wallT, wallH, 2 * G + 2 * wallT), goalMat, wallPhysics, tag);
        }

        // ボール
        var ball = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        ball.name = "Ball";
        ball.tag = BallTag;
        ball.transform.SetParent(root.transform, false);
        ball.transform.localScale = Vector3.one * (2 * BallArena.BallRadius);
        ball.transform.localPosition = new Vector3(0, BallArena.BallRadius, 0);
        ball.GetComponent<MeshRenderer>().sharedMaterial = ballMat;
        ball.GetComponent<Collider>().sharedMaterial = ballPhysics;
        var ballBody = ball.AddComponent<Rigidbody>();
        ballBody.mass = 0.5f;
        ballBody.linearDamping = 0.4f;
        ballBody.angularDamping = 0.4f;
        ballBody.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
        ballBody.interpolation = RigidbodyInterpolation.Interpolate;
        arena.BallBody = ballBody;

        var agents = new List<BallAgent>();
        for (var i = 0; i < 4; i++)
            agents.Add(MakeAgent(root.transform, arena, i / 2, i % 2, i / 2 == 0 ? blueMat : orangeMat, wallPhysics));
        arena.Agents = agents.ToArray();
        return arena;
    }

    static BallAgent MakeAgent(Transform parent, BallArena arena, int team, int index, Material material, PhysicsMaterial physics)
    {
        var obj = new GameObject(team == 0 ? $"Blue{index}" : $"Orange{index}");
        obj.tag = team == 0 ? BlueTag : OrangeTag;
        obj.transform.SetParent(parent, false);
        var shape = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        shape.name = "Body";
        shape.tag = obj.tag;
        shape.transform.SetParent(obj.transform, false);
        shape.transform.localScale = new Vector3(2 * BallArena.AgentRadius, 0.5f, 2 * BallArena.AgentRadius);  // 高さ 1 m
        shape.GetComponent<MeshRenderer>().sharedMaterial = material;
        UnityEngine.Object.DestroyImmediate(shape.GetComponent<Collider>());
        var collider = obj.AddComponent<CapsuleCollider>();
        collider.radius = BallArena.AgentRadius;
        collider.height = 1f;
        collider.sharedMaterial = physics;
        // 前の向きの印(白い小さな箱)
        var nose = GameObject.CreatePrimitive(PrimitiveType.Cube);
        nose.name = "Nose";
        UnityEngine.Object.DestroyImmediate(nose.GetComponent<Collider>());
        nose.transform.SetParent(obj.transform, false);
        nose.transform.localPosition = new Vector3(0, 0.25f, BallArena.AgentRadius);
        nose.transform.localScale = new Vector3(0.25f, 0.15f, 0.2f);
        nose.GetComponent<MeshRenderer>().sharedMaterial = SaveMaterial("Nose", Color.white);

        var rb = obj.AddComponent<Rigidbody>();
        rb.useGravity = false;
        rb.mass = 10f;
        rb.constraints = RigidbodyConstraints.FreezePositionY | RigidbodyConstraints.FreezeRotationX | RigidbodyConstraints.FreezeRotationZ;
        rb.collisionDetectionMode = CollisionDetectionMode.ContinuousSpeculative;
        rb.interpolation = RigidbodyInterpolation.Interpolate;

        var agent = obj.AddComponent<BallAgent>();
        agent.Team = team;
        agent.Index = index;
        agent.Arena = arena;
        var behavior = obj.GetComponent<BehaviorParameters>();
        behavior.BehaviorName = Behavior;
        behavior.BrainParameters.VectorObservationSize = 3;
        behavior.BrainParameters.NumStackedVectorObservations = 3;
        behavior.BrainParameters.ActionSpec = ActionSpec.MakeDiscrete(BallAgent.Branches);
        behavior.DeterministicInference = true;
        var requester = obj.AddComponent<DecisionRequester>();
        requester.DecisionPeriod = 5;  // デモ: 物理 0.02 秒 × 5 = 0.1 秒ごと(学習では BallTraining が 1 にして自分で数える)
        requester.TakeActionsBetweenDecisions = false;  // 蹴るは判断のときだけ(学習と同じ)

        // 光線: 当たった物の種類は、自分のチームから見た向きで並べる
        var own = team == 0 ? BlueTag : OrangeTag;
        var opp = team == 0 ? OrangeTag : BlueTag;
        var ownGoal = team == 0 ? WestGoalTag : EastGoalTag;
        var oppGoal = team == 0 ? EastGoalTag : WestGoalTag;
        var tags = new List<string> { BallTag, own, opp, ownGoal, oppGoal, WallTag };
        if (!useCamera)
        {
            AddRays(obj.transform, "RayFront", 0f, 6, 90f, tags);
            AddRays(obj.transform, "RayBack", 180f, 1, 45f, tags);
            return agent;
        }
        // 前向きのカメラ(目の高さ 0.6 m、少し下向き)。画面には描かず、CameraSensor が観測のときだけ描く
        var camera = new GameObject("Eye").AddComponent<Camera>();
        camera.transform.SetParent(obj.transform, false);
        camera.transform.localPosition = new Vector3(0, 0.6f, BallArena.AgentRadius + 0.15f);  // 体と前の印より前に置き、自分は映さない
        camera.transform.localRotation = Quaternion.Euler(15, 0, 0);
        camera.fieldOfView = 100;
        camera.nearClipPlane = 0.05f;
        camera.farClipPlane = 30f;  // 隣の場(40 m 先)は映らない
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = Color.black;
        camera.enabled = false;
        var view = camera.gameObject.AddComponent<BallTeamView>();  // 橙のカメラには色を入れ替えて映す
        view.Team = team;
        view.Blue = SaveMaterial("Blue", new Color(0.2f, 0.45f, 0.95f));
        view.Orange = SaveMaterial("Orange", new Color(0.98f, 0.55f, 0.15f));
        var sensor = obj.AddComponent<CameraSensorComponent>();
        sensor.Camera = camera;
        sensor.SensorName = "FrontCamera";  // 名前の順で数値の観測(VectorSensor)より先に並ぶ
        sensor.Width = ImageSize;
        sensor.Height = ImageSize;
        sensor.Grayscale = false;
        sensor.ObservationStacks = 3;
        sensor.CompressionType = SensorCompressionType.None;
        return agent;
    }

    static void AddRays(Transform agent, string name, float yaw, int raysPerDirection, float maxDegrees, List<string> tags)
    {
        var obj = new GameObject(name);
        obj.transform.SetParent(agent, false);
        obj.transform.localRotation = Quaternion.Euler(0, yaw, 0);
        var rays = obj.AddComponent<RayPerceptionSensorComponent3D>();
        rays.SensorName = name;
        rays.DetectableTags = tags;
        rays.RaysPerDirection = raysPerDirection;
        rays.MaxRayDegrees = maxDegrees;
        rays.SphereCastRadius = 0.2f;
        rays.RayLength = 30f;  // 場の対角(約 29 m)まで届く長さ
        rays.ObservationStacks = 3;
        // エージェントの中心(高さ 0.5 m)から 0.2 m 下(ボールの中心 0.25 m に近い高さ)で水平に飛ばす
        rays.StartVerticalOffset = -0.2f;
        rays.EndVerticalOffset = -0.2f;
    }

    static GameObject Box(string name, Transform parent, Vector3 position, Vector3 size, Material material, PhysicsMaterial physics, string tag)
    {
        var box = GameObject.CreatePrimitive(PrimitiveType.Cube);
        box.name = name;
        box.transform.SetParent(parent, false);
        box.transform.localPosition = position;
        box.transform.localScale = size;
        box.GetComponent<MeshRenderer>().sharedMaterial = material;
        if (physics != null) box.GetComponent<Collider>().sharedMaterial = physics;
        if (tag != null) box.tag = tag;
        return box;
    }

    static void EnsureTag(string tag)
    {
        var manager = new SerializedObject(AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/TagManager.asset")[0]);
        var tags = manager.FindProperty("tags");
        for (var i = 0; i < tags.arraySize; i++)
            if (tags.GetArrayElementAtIndex(i).stringValue == tag) return;
        tags.InsertArrayElementAtIndex(tags.arraySize);
        tags.GetArrayElementAtIndex(tags.arraySize - 1).stringValue = tag;
        manager.ApplyModifiedPropertiesWithoutUndo();
    }

    static Material SaveMaterial(string name, Color color)
    {
        var material = new Material(Shader.Find("Standard")) { color = color };
        return (Material)SaveAsset(material, $"{name}.mat");
    }

    static UnityEngine.Object SaveAsset(UnityEngine.Object asset, string fileName)
    {
        var path = $"{Dir}/Materials/{fileName}";
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        var existing = AssetDatabase.LoadAssetAtPath<UnityEngine.Object>(path);
        if (existing != null && existing.GetType() == asset.GetType())
        {
            EditorUtility.CopySerialized(asset, existing);
            return existing;
        }
        AssetDatabase.CreateAsset(asset, path);
        return asset;
    }
}
