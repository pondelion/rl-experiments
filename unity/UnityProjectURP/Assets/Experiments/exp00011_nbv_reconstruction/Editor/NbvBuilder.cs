using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

/// <summary>
/// exp00011 の NBV(次に撮る視点の選択)と 3D 再構築のシーンを作る。
///
/// 床・空・太陽・カメラ・後処理・物の生成器を置いて保存する(物は保存しない。Python の求めに応じて seed から作る)。
///     Unity.exe -batchmode -quit -projectPath ... -executeMethod NbvBuilder.Build
/// </summary>
public static class NbvBuilder
{
    const string Dir = "Assets/Experiments/exp00011_nbv_reconstruction";
    public const string ScenePath = Dir + "/Scenes/NbvReconstruction.unity";

    [MenuItem("RL Experiments/exp00011/Build NBV Scene")]
    public static void Build()
    {
        Directory.CreateDirectory(Dir + "/Scenes");
        Directory.CreateDirectory(Dir + "/Materials");
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var lit = Shader.Find("Universal Render Pipeline/Lit");

        var sky = new Material(Shader.Find("Skybox/Procedural"));
        sky.SetFloat("_AtmosphereThickness", 0.9f);
        AssetDatabase.CreateAsset(sky, Dir + "/Materials/Sky.mat");
        RenderSettings.skybox = sky;
        RenderSettings.ambientMode = AmbientMode.Skybox;

        var sun = new GameObject("Sun").AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.shadows = LightShadows.Soft;
        sun.color = new Color(1f, 0.97f, 0.92f);
        RenderSettings.sun = sun;

        var floorMat = new Material(lit);
        floorMat.SetColor("_BaseColor", new Color(0.6f, 0.6f, 0.58f));
        floorMat.SetFloat("_Smoothness", 0.1f);
        AssetDatabase.CreateAsset(floorMat, Dir + "/Materials/Floor.mat");
        var floor = GameObject.CreatePrimitive(PrimitiveType.Plane);
        floor.name = "Floor";
        Object.DestroyImmediate(floor.GetComponent<Collider>());
        floor.transform.localScale = new Vector3(2f, 1f, 2f);  // 20 m 四方
        floor.GetComponent<Renderer>().sharedMaterial = floorMat;

        var gen = new GameObject("ObjectGenerator").AddComponent<NbvObjectGenerator>();
        gen.Sun = sun;
        gen.Floor = floor.GetComponent<Renderer>();
        gen.LitShader = lit;

        var camGo = new GameObject("Main Camera") { tag = "MainCamera" };
        var cam = camGo.AddComponent<Camera>();
        cam.nearClipPlane = 0.05f;
        cam.farClipPlane = 30f;
        cam.fieldOfView = 40f;
        camGo.AddComponent<AudioListener>();
        // 後処理は使わない(後処理を入れたビルドでは UberPost のシェーダーが除かれ、RGB が真っ黒になった)
        camGo.AddComponent<UniversalAdditionalCameraData>().renderPostProcessing = false;
        camGo.transform.position = new Vector3(0, 1.2f, 2f);
        camGo.transform.LookAt(new Vector3(0, 0.35f, 0));

        var capture = camGo.AddComponent<NbvCapture>();
        var depthMat = new Material(Shader.Find("Hidden/GT/ObjectDepth"));
        AssetDatabase.CreateAsset(depthMat, Dir + "/Materials/GT_ObjectDepth.mat");
        capture.DepthMaterial = depthMat;
        capture.Floor = gen.Floor;
        var stream = camGo.AddComponent<NbvStreamClient>();  // 起動の引数に -streamPort があるときだけ動く
        stream.Generator = gen;
        stream.Capture = capture;
        stream.Cam = cam;

        // Web のデモ(起動の引数に -streamPort があるときは何もしない)。ページからは SendMessage("Demo", ...) で操作する
        var voxelMat = new Material(lit);
        voxelMat.SetFloat("_Smoothness", 0.2f);
        AssetDatabase.CreateAsset(voxelMat, Dir + "/Materials/Voxel.mat");
        var markerMat = new Material(lit);
        markerMat.SetFloat("_Smoothness", 0.3f);
        AssetDatabase.CreateAsset(markerMat, Dir + "/Materials/Marker.mat");
        var demo = new GameObject("Demo").AddComponent<NbvDemo>();
        demo.Generator = gen;
        demo.ViewCam = cam;
        demo.Capture = capture;
        demo.VoxelMaterial = voxelMat;
        demo.MarkerMaterial = markerMat;
        demo.Data = AssetDatabase.LoadAssetAtPath<TextAsset>(Dir + "/Resources/nbv_demo.json");

        EditorSceneManager.SaveScene(scene, ScenePath);
        AssetDatabase.SaveAssets();
        Debug.Log($"[NbvBuilder] saved {ScenePath}");
    }
}
