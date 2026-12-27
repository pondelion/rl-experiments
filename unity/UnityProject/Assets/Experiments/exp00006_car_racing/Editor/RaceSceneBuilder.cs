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
/// exp00006 の場面を作る・モデルを量子化する・デモにモデルを割り当てる(エディタのバッチモードから呼ぶ)。
///
///   RaceSceneBuilder.Build: 場面を作り直して保存する
///   RaceSceneBuilder.Quantize -model 元の ONNX -type Uint8 -out 保存先.sentis
///   RaceSceneBuilder.AssignModels -models 名前=パス,... [-labels 表示名;...]
/// </summary>
public static class RaceSceneBuilder
{
    const string Dir = "Assets/Experiments/exp00006_car_racing";
    public const string ScenePath = Dir + "/Scenes/CarRacing.unity";
    public const string RayBehavior = "RaceRay", CameraBehavior = "RaceCamera";
    const int MarkerLayer = 5;  // 真上のカメラだけに見せる印(UI の層)

    [MenuItem("RL Experiments/exp00006/Build Scene")]
    public static void Build()
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        RenderSettings.skybox = null;
        RenderSettings.ambientMode = AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(0.55f, 0.55f, 0.6f);
        var sun = new GameObject("Sun").AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.intensity = 1.0f;
        sun.shadows = LightShadows.None;
        sun.transform.rotation = Quaternion.Euler(50, -30, 0);

        var lane = new GameObject("Lane0");
        var track = new GameObject("Track").AddComponent<RaceTrack>();
        track.transform.SetParent(lane.transform, false);
        track.RoadMaterial = SaveMaterial("Road", new Color(0.28f, 0.28f, 0.3f));
        track.WallMaterial = SaveMaterial("Wall", new Color(0.9f, 0.35f, 0.25f));
        track.GroundMaterial = SaveMaterial("Ground", new Color(0.35f, 0.55f, 0.3f));
        // 道路・壁・地面の色をコースごとに変える(カメラの条件の見た目の汎化用。距離センサーには影響しない)
        track.RandomizeColors = true;

        var bodyMaterial = SaveMaterial("Body", new Color(0.2f, 0.45f, 0.95f));
        var markerMaterial = SaveMaterial("Marker", new Color(1f, 0.85f, 0.1f));
        var rayCar = MakeCar("RayCar", lane.transform, track, true, bodyMaterial, markerMaterial, out _);
        var cameraCar = MakeCar("CameraCar", lane.transform, track, false, bodyMaterial, markerMaterial, out var sensorCamera);
        cameraCar.gameObject.SetActive(false);

        var training = new GameObject("Training").AddComponent<RaceTraining>();
        training.Template = lane;

        var follow = new GameObject("Follow").AddComponent<Camera>();
        follow.clearFlags = CameraClearFlags.SolidColor;
        follow.backgroundColor = new Color(0.6f, 0.75f, 0.9f);
        follow.fieldOfView = 60;
        follow.cullingMask = ~(1 << MarkerLayer);
        follow.gameObject.AddComponent<AudioListener>();

        var overview = new GameObject("Overview").AddComponent<Camera>();
        overview.orthographic = true;
        overview.orthographicSize = 100;
        overview.transform.position = new Vector3(0, 200, 0);
        overview.transform.rotation = Quaternion.Euler(90, 0, 0);
        overview.rect = new Rect(0.74f, 0.62f, 0.25f, 0.36f);
        overview.clearFlags = CameraClearFlags.SolidColor;
        overview.backgroundColor = new Color(0.15f, 0.16f, 0.18f);
        overview.depth = 1;

        // 方策が見ている画像の表示用(センサーのカメラと同じ位置・向き。84 × 84 に描いて左下に出す)
        var agentView = UnityEngine.Object.Instantiate(sensorCamera.gameObject, sensorCamera.transform.parent).GetComponent<Camera>();
        agentView.name = "AgentView";
        agentView.enabled = false;

        var demo = new GameObject("Demo").AddComponent<RaceDemo>();
        demo.Track = track;
        demo.RayCar = rayCar;
        demo.CameraCar = cameraCar;
        demo.Follow = follow;
        demo.Overview = overview;
        demo.AgentView = agentView;
        demo.RayMaterial = SaveMaterial("RayLine", new Color(1f, 0.9f, 0.2f));

        Directory.CreateDirectory(Path.GetDirectoryName(ScenePath));
        EditorSceneManager.SaveScene(scene, ScenePath);
        Debug.Log($"[RaceSceneBuilder] saved {ScenePath}");
    }

    static CarAgent MakeCar(string name, Transform parent, RaceTrack track, bool useRays, Material body, Material marker,
                            out Camera sensorCamera)
    {
        var obj = new GameObject(name);
        obj.transform.SetParent(parent, false);
        var shape = GameObject.CreatePrimitive(PrimitiveType.Cube);
        shape.name = "Body";
        shape.transform.SetParent(obj.transform, false);
        shape.transform.localScale = new Vector3(1.8f, 1f, 4f);
        shape.GetComponent<MeshRenderer>().sharedMaterial = body;
        var sign = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        sign.name = "Marker";
        UnityEngine.Object.DestroyImmediate(sign.GetComponent<Collider>());
        sign.transform.SetParent(obj.transform, false);
        sign.transform.localPosition = new Vector3(0, 20, 0);
        sign.transform.localScale = Vector3.one * 9f;
        sign.layer = MarkerLayer;
        sign.GetComponent<MeshRenderer>().sharedMaterial = marker;

        var rb = obj.AddComponent<Rigidbody>();
        rb.useGravity = false;
        rb.constraints = RigidbodyConstraints.FreezePositionY | RigidbodyConstraints.FreezeRotationX | RigidbodyConstraints.FreezeRotationZ;
        rb.collisionDetectionMode = CollisionDetectionMode.ContinuousSpeculative;
        rb.interpolation = RigidbodyInterpolation.Interpolate;

        var agent = obj.AddComponent<CarAgent>();
        agent.Track = track;
        agent.UseRays = useRays;
        var behavior = obj.GetComponent<BehaviorParameters>();
        behavior.BehaviorName = useRays ? RayBehavior : CameraBehavior;
        behavior.BrainParameters.VectorObservationSize = useRays ? CarAgent.VectorSizeWithRays : CarAgent.VectorSizeWithoutRays;
        behavior.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(2);
        behavior.DeterministicInference = true;
        var requester = obj.AddComponent<DecisionRequester>();
        requester.DecisionPeriod = 5;  // デモ: 物理 0.02 秒 × 5 = 0.1 秒ごと(学習では RaceTraining が 1 にして自分で数える)
        requester.TakeActionsBetweenDecisions = true;

        sensorCamera = null;
        if (!useRays)
        {
            sensorCamera = new GameObject("FrontCamera").AddComponent<Camera>();
            sensorCamera.transform.SetParent(obj.transform, false);
            sensorCamera.transform.localPosition = new Vector3(0, 1.4f, 0.5f);
            sensorCamera.transform.localRotation = Quaternion.Euler(8, 0, 0);
            sensorCamera.fieldOfView = 90;
            sensorCamera.clearFlags = CameraClearFlags.SolidColor;
            sensorCamera.backgroundColor = new Color(0.6f, 0.75f, 0.9f);
            sensorCamera.cullingMask = ~(1 << MarkerLayer);
            sensorCamera.enabled = false;
            var sensor = obj.AddComponent<CameraSensorComponent>();
            sensor.Camera = sensorCamera;
            sensor.SensorName = "FrontCamera";
            sensor.Width = 84;
            sensor.Height = 84;
            sensor.Grayscale = false;
            // 圧縮なしで送る(PNG にすると、Unity の圧縮と Python の展開の分で 4 × 32 台のとき 441 → 287 回/秒に遅くなった)
            sensor.CompressionType = SensorCompressionType.None;
        }
        return agent;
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
        Debug.Log($"[RaceSceneBuilder] quantized {src} -> {dst} ({type})");
    }

    public static void AssignModels()
    {
        var pairs = GetArg("-models").Split(',').Select(p => p.Split('=')).ToArray();
        var scene = EditorSceneManager.OpenScene(ScenePath);
        var demo = UnityEngine.Object.FindFirstObjectByType<RaceDemo>();
        demo.ModelNames = pairs.Select(p => p[0]).ToArray();
        demo.ModelLabels = OptionalArg("-labels")?.Split(';') ?? new string[0];
        demo.Models = pairs.Select(p =>
        {
            AssetDatabase.ImportAsset(p[1]);
            return AssetDatabase.LoadAssetAtPath<ModelAsset>(p[1]) ?? throw new ArgumentException($"model not found: {p[1]}");
        }).ToArray();
        EditorUtility.SetDirty(demo);
        EditorSceneManager.SaveScene(scene);
        Debug.Log($"[RaceSceneBuilder] assigned {string.Join(", ", demo.ModelNames)}");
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
