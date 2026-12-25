using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// <summary>
/// exp00001 の場面(床・目標の箱・球のエージェント・カメラ・ライト)をコードで作って保存する。
///
/// エディタのメニュー「RL Experiments/exp00001/Build Scene」か、
/// バッチモードの -executeMethod HelloWorldSceneBuilder.Build で実行する。
/// </summary>
public static class HelloWorldSceneBuilder
{
    public const string ScenePath = "Assets/Experiments/exp00001_hello_world/Scenes/HelloWorld.unity";

    /// <summary>ML-Agents の Python 側の設定(yaml)で使う名前。</summary>
    public const string BehaviorName = "RollerBall";

    [MenuItem("RL Experiments/exp00001/Build Scene")]
    public static void Build()
    {
        var scene = EditorSceneManager.NewScene(NewSceneSetup.DefaultGameObjects, NewSceneMode.Single);

        // カメラを斜め上から床全体が見える位置に置く(既定のライトはそのまま使う)
        var camera = Camera.main.transform;
        camera.position = new Vector3(0, 18, -16);
        camera.rotation = Quaternion.Euler(50, 0, 0);

        // 床(Plane は 1 倍で 10 x 10。2 倍にして 20 x 20)
        var floor = GameObject.CreatePrimitive(PrimitiveType.Plane);
        floor.name = "Floor";
        floor.transform.localScale = new Vector3(2, 1, 2);

        // 目標の箱
        var target = GameObject.CreatePrimitive(PrimitiveType.Cube);
        target.name = "Target";
        target.transform.position = new Vector3(3, 0.5f, 3);
        SetColor(target, new Color(0.95f, 0.6f, 0.1f));

        // 球のエージェント
        var agentObj = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        agentObj.name = "RollerAgent";
        agentObj.transform.position = new Vector3(0, 0.5f, 0);
        SetColor(agentObj, new Color(0.2f, 0.5f, 0.95f));
        // 速度の減衰: 力を緩めると自然に止まるようにする(0 だと止まりにくく、床から落ちやすい)
        var body = agentObj.AddComponent<Rigidbody>();
        body.linearDamping = 1f;

        // Agent を付けると BehaviorParameters も自動で付く
        var agent = agentObj.AddComponent<RollerAgent>();
        agent.Target = target.transform;
        // 目標に届かないまま転がり続けるエピソードを打ち切る上限のステップ数
        agent.MaxStep = 1000;

        var behavior = agentObj.GetComponent<BehaviorParameters>();
        behavior.BehaviorName = BehaviorName;
        behavior.BrainParameters.VectorObservationSize = 8;
        behavior.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(2);

        // 10 物理ステップに 1 回、方策に行動を決めさせる(間のステップは同じ行動を続ける)
        var requester = agentObj.AddComponent<DecisionRequester>();
        requester.DecisionPeriod = 10;
        requester.TakeActionsBetweenDecisions = true;

        System.IO.Directory.CreateDirectory(System.IO.Path.GetDirectoryName(ScenePath));
        EditorSceneManager.SaveScene(scene, ScenePath);
        EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
        Debug.Log($"[HelloWorldSceneBuilder] saved {ScenePath}");
    }

    /// <summary>
    /// 学習済みの方策(ONNX)を場面のエージェントに入れ、推論だけで動く設定にして保存する。
    ///
    /// バッチモードの -executeMethod HelloWorldSceneBuilder.AssignModel -model Assets/.../policy.onnx で使う。
    /// </summary>
    public static void AssignModel()
    {
        var args = System.Environment.GetCommandLineArgs();
        var modelPath = args[System.Array.IndexOf(args, "-model") + 1];
        AssetDatabase.ImportAsset(modelPath);
        var model = AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(modelPath);
        if (model == null) throw new System.ArgumentException($"model not found: {modelPath}");

        var scene = EditorSceneManager.OpenScene(ScenePath);
        var behavior = Object.FindFirstObjectByType<BehaviorParameters>();
        behavior.Model = model;
        behavior.BehaviorType = BehaviorType.InferenceOnly; // Python とつながなくても方策で動かす
        behavior.InferenceDevice = InferenceDevice.Burst;   // CPU で推論(Web では WebAssembly になる)
        behavior.DeterministicInference = true;             // 分布の平均の行動を使う(評価と同じ)
        EditorSceneManager.SaveScene(scene);
        Debug.Log($"[HelloWorldSceneBuilder] assigned {modelPath}");
    }

    static void SetColor(GameObject obj, Color color)
    {
        // 共有のマテリアルを汚さないよう、新しいマテリアルを作って保存する
        var renderer = obj.GetComponent<Renderer>();
        var material = new Material(renderer.sharedMaterial) { color = color };
        var path = $"Assets/Experiments/exp00001_hello_world/Materials/{obj.name}.mat";
        System.IO.Directory.CreateDirectory(System.IO.Path.GetDirectoryName(path));
        AssetDatabase.DeleteAsset(path); // 作り直すときに前のものを消す(なければ何もしない)
        AssetDatabase.CreateAsset(material, path);
        renderer.sharedMaterial = material;
    }
}
