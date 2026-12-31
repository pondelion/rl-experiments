using System.IO;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// マグカップを掛ける課題の場面(Scenes/MugHang.unity)を作る(-executeMethod ArmSceneBuilder.Build)。
/// 場 1 つ(机・腕・MugTask・ArmAgent)を Template として置き、学習のときは ArmTraining が複製して並べる。
/// </summary>
public static class ArmSceneBuilder
{
    const string Dir = ArmBuilder.Dir;
    public const string ScenePath = Dir + "/Scenes/MugHang.unity";
    public const string Behavior = "ArmMug";

    [MenuItem("RL Experiments/exp00012/Build Mug Scene")]
    public static void Build()
    {
        Directory.CreateDirectory(Dir + "/Scenes");
        Directory.CreateDirectory(Dir + "/Materials");
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var lit = Shader.Find("Universal Render Pipeline/Lit");
        Material Mat(string name, Color c, float smooth)
        {
            var m = new Material(lit);
            m.SetColor("_BaseColor", c);
            m.SetFloat("_Smoothness", smooth);
            AssetDatabase.CreateAsset(m, $"{Dir}/Materials/{name}.mat");
            return m;
        }
        PhysicsMaterial Phys(string name, float friction)
        {
            var m = new PhysicsMaterial(name) { staticFriction = friction, dynamicFriction = friction, frictionCombine = PhysicsMaterialCombine.Average };
            AssetDatabase.CreateAsset(m, $"{Dir}/Materials/{name}.physicMaterial");
            return m;
        }

        RenderSettings.ambientMode = AmbientMode.Trilight;
        RenderSettings.ambientSkyColor = new Color(0.75f, 0.78f, 0.82f);
        RenderSettings.ambientEquatorColor = new Color(0.55f, 0.55f, 0.55f);
        RenderSettings.ambientGroundColor = new Color(0.3f, 0.3f, 0.3f);
        var sun = new GameObject("Sun").AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.shadows = LightShadows.Soft;
        sun.transform.rotation = Quaternion.Euler(55f, -30f, 0f);

        var cam = new GameObject("ViewCamera").AddComponent<Camera>();
        cam.transform.position = new Vector3(1.1f, 0.9f, -0.2f);
        cam.transform.LookAt(new Vector3(0f, 0.15f, 0.45f));
        cam.fieldOfView = 45f;
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = new Color(0.82f, 0.84f, 0.86f);

        var fingerPhys = Phys("FingerPad", 1.0f);   // 指の当たり(ゴムに近い)
        var mugPhys = Phys("Mug", 0.6f);
        var hookPhys = Phys("Hook", 0.5f);
        var tablePhys = Phys("Table", 0.5f);

        var area = new GameObject("Area0");
        var table = GameObject.CreatePrimitive(PrimitiveType.Cube);
        table.name = "Table";
        table.transform.SetParent(area.transform, false);
        table.transform.localPosition = new Vector3(0f, -0.02f, 0.4f);
        table.transform.localScale = new Vector3(1.4f, 0.04f, 1.1f);
        table.GetComponent<MeshRenderer>().sharedMaterial = Mat("Table", new Color(0.72f, 0.66f, 0.58f), 0.2f);
        table.GetComponent<Collider>().sharedMaterial = tablePhys;

        var arm = ArmBuilder.Build(area.transform);
        foreach (var f in arm.Fingers) foreach (var c in f.GetComponentsInChildren<Collider>()) c.sharedMaterial = fingerPhys;
        var task = area.AddComponent<MugTask>();
        task.Arm = arm;
        task.Table = table.GetComponent<Collider>();
        task.MugMaterial = Mat("Mug", Color.white, 0.6f);
        task.HookMaterial = Mat("Hook", Color.white, 0.3f);
        task.MugPhysics = mugPhys;
        task.HookPhysics = hookPhys;

        var behavior = area.AddComponent<BehaviorParameters>();
        behavior.BehaviorName = Behavior;
        behavior.BrainParameters.VectorObservationSize = ArmAgent.ObsSize;
        behavior.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(ArmAgent.ActionSize);
        behavior.DeterministicInference = true;
        var agent = area.AddComponent<ArmAgent>();
        agent.Arm = arm;
        agent.Task = task;
        var requester = area.AddComponent<DecisionRequester>();
        requester.DecisionPeriod = 50;   // デモ: 物理 0.002 秒 × 50 = 0.1 秒ごと(学習では ArmTraining が 1 にして自分で数える)
        requester.TakeActionsBetweenDecisions = true;

        var training = new GameObject("Training").AddComponent<ArmTraining>();
        training.Template = area;

        EditorSceneManager.SaveScene(scene, ScenePath);
        AssetDatabase.SaveAssets();
        Debug.Log($"[ArmSceneBuilder] saved {ScenePath}");
    }
}
