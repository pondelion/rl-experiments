using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

/// <summary>
/// exp00010 のトマト温室シーンを作る・撮影するエディタ用の処理。
///
/// - Build: 材質・空・太陽・カメラ・後処理・生成器を置いたシーンを保存する(植物などの生成物は保存しない。再生時に作る)。
/// - Capture(バッチ用): シーンを開き、seed を変えながら場面を作って画像と正解データを書き出す。
///     Unity.exe -batchmode -quit -projectPath ... -executeMethod GreenhouseBuilder.Capture
///               -gtOut &lt;出力先&gt; -gtCount 5 -gtSeed 1
/// </summary>
public static class GreenhouseBuilder
{
    const string Dir = "Assets/Experiments/exp00010_greenhouse_tomato";
    const string ScenePath = Dir + "/Scenes/GreenhouseTomato.unity";

    [MenuItem("RL Experiments/exp00010/Build Greenhouse Scene")]
    public static void Build()
    {
        Directory.CreateDirectory(Dir + "/Scenes");
        Directory.CreateDirectory(Dir + "/Materials");
        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

        // 熟度 8 段階の実の色(緑 → 橙 → 赤)。
        var green = new Color(0.22f, 0.42f, 0.1f);
        var orange = new Color(0.85f, 0.42f, 0.08f);
        var red = new Color(0.62f, 0.05f, 0.03f);
        var fruits = new Material[8];
        for (var i = 0; i < fruits.Length; i++)
        {
            var t = i / (fruits.Length - 1f);
            var c = t < 0.5f ? Color.Lerp(green, orange, t * 2f) : Color.Lerp(orange, red, t * 2f - 1f);
            fruits[i] = Lit($"Fruit_{i}", c, 0.75f);
        }
        var leaves = new[]
        {
            Lit("Leaf_0", new Color(0.16f, 0.32f, 0.08f), 0.3f, true),
            Lit("Leaf_1", new Color(0.2f, 0.36f, 0.1f), 0.3f, true),
            Lit("Leaf_2", new Color(0.13f, 0.28f, 0.09f), 0.3f, true),
        };

        var genGo = new GameObject("Greenhouse");
        var gen = genGo.AddComponent<GreenhouseGenerator>();
        gen.FruitMaterials = fruits;
        gen.LeafMaterials = leaves;
        gen.StemMaterial = Lit("Stem", new Color(0.25f, 0.4f, 0.12f), 0.2f, true);
        gen.GroundMaterial = Lit("Ground", new Color(0.78f, 0.78f, 0.75f), 0.1f);
        gen.StructureMaterial = Lit("Structure", new Color(0.7f, 0.72f, 0.74f), 0.5f, false, 0.6f);
        gen.PipeMaterial = Lit("Pipe", new Color(0.8f, 0.8f, 0.82f), 0.7f, false, 0.9f);
        gen.SlabMaterial = Lit("Slab", new Color(0.92f, 0.92f, 0.9f), 0.2f);
        gen.StringMaterial = Lit("String", new Color(0.9f, 0.9f, 0.85f), 0.1f);
        LoadGroundTextures(gen);

        // 空と環境光。
        var sky = new Material(Shader.Find("Skybox/Procedural"));
        sky.SetFloat("_AtmosphereThickness", 0.9f);
        AssetDatabase.CreateAsset(sky, Dir + "/Materials/Sky.mat");
        RenderSettings.skybox = sky;
        RenderSettings.ambientMode = AmbientMode.Skybox;
        // 霧をシーンで有効にしておく(ビルドで URP が霧のシェーダーの版を除かないように。濃さは天候で決める)。
        RenderSettings.fog = true;
        RenderSettings.fogMode = FogMode.Exponential;
        RenderSettings.fogDensity = 0f;

        var sunGo = new GameObject("Sun");
        var sun = sunGo.AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.shadows = LightShadows.Soft;
        sun.color = new Color(1f, 0.97f, 0.92f);
        RenderSettings.sun = sun;
        gen.Sun = sun;

        var camGo = new GameObject("Main Camera") { tag = "MainCamera" };
        var cam = camGo.AddComponent<Camera>();
        cam.nearClipPlane = 0.05f;
        cam.farClipPlane = 60f;
        camGo.AddComponent<AudioListener>();
        camGo.AddComponent<UniversalAdditionalCameraData>().renderPostProcessing = true;
        gen.TargetCamera = cam;

        var capture = camGo.AddComponent<GroundTruthCapture>();
        var idMat = new Material(Shader.Find("Hidden/GT/InstanceId"));
        AssetDatabase.CreateAsset(idMat, Dir + "/Materials/GT_InstanceId.mat");
        capture.IdMaterial = idMat;
        var stream = camGo.AddComponent<GreenhouseStreamClient>();  // 起動の引数に -streamPort があるときだけ動く
        stream.Generator = gen;
        stream.Capture = capture;
        // Web のデモ用: ページから SendMessage("Demo", ...) で場面を変える。左上に fps を出す
        var demo = new GameObject("Demo").AddComponent<GreenhouseDemo>();
        demo.Generator = gen;

        // 後処理: ACES のトーンマップと弱いブルーム。
        var profile = ScriptableObject.CreateInstance<VolumeProfile>();
        profile.Add<Tonemapping>(true).mode.Override(TonemappingMode.ACES);
        var bloom = profile.Add<Bloom>(true);
        bloom.intensity.Override(0.15f);
        AssetDatabase.CreateAsset(profile, Dir + "/Materials/PostProfile.asset");
        var volume = new GameObject("Global Volume").AddComponent<Volume>();
        volume.isGlobal = true;
        volume.sharedProfile = profile;

        EditorSceneManager.SaveScene(scene, ScenePath);
        AssetDatabase.SaveAssets();
        Debug.Log($"[GreenhouseBuilder] saved {ScenePath}");
    }

    /// <summary>エディタ上で場面を作って見る(保存はしない)。</summary>
    [MenuItem("RL Experiments/exp00010/Preview Generate")]
    public static void Preview()
    {
        var gen = UnityEngine.Object.FindFirstObjectByType<GreenhouseGenerator>();
        gen.Generate(gen.Seed);
        gen.RandomizeView(gen.Seed);
        DynamicGI.UpdateEnvironment();
    }

    public static void Capture()
    {
        var outDir = GetArg("-gtOut") ?? throw new ArgumentException("-gtOut is required");
        var count = int.Parse(GetArg("-gtCount") ?? "5");
        var seed = int.Parse(GetArg("-gtSeed") ?? "1");
        EditorSceneManager.OpenScene(ScenePath);
        var gen = UnityEngine.Object.FindFirstObjectByType<GreenhouseGenerator>();
        var capture = UnityEngine.Object.FindFirstObjectByType<GroundTruthCapture>();
        gen.SceneVersion = int.Parse(GetArg("-sceneVersion") ?? "1");
        // 見た目の比較用: 実の材質の複製(アセットは変えない)の smoothness と環境の反射を変える
        var smooth = GetArg("-fruitSmoothness");
        var envRefl = GetArg("-fruitEnvRefl");
        if (smooth != null || envRefl != null)
            gen.FruitMaterials = Array.ConvertAll(gen.FruitMaterials, m =>
            {
                var c = new Material(m);
                if (smooth != null) c.SetFloat("_Smoothness", float.Parse(smooth));
                if (envRefl == "0")
                {
                    c.SetFloat("_EnvironmentReflections", 0f);
                    c.EnableKeyword("_ENVIRONMENTREFLECTIONS_OFF");
                }
                return c;
            });
        DynamicGI.UpdateEnvironment();
        for (var i = 0; i < count; i++)
        {
            var t0 = DateTime.Now;
            gen.Generate(seed + i);
            var t1 = DateTime.Now;
            // 見えている実が上限を超えたら、カメラ(と天候)を変えて撮り直す。
            var attempt = 0;
            do gen.RandomizeView(seed + i, attempt);
            while (!capture.Capture(gen.TargetCamera, gen, outDir, i) && ++attempt < 50);
            Debug.Log($"[GreenhouseBuilder] frame {i}: fruits={gen.Fruits.Count} retakes={attempt} " +
                      $"generate={(t1 - t0).TotalSeconds:F2}s capture={(DateTime.Now - t1).TotalSeconds:F2}s");
        }
    }

    /// <summary>
    /// download_ground_textures.py で置いた地面の写真テクスチャを生成器に登録する。
    /// 法線マップは法線マップとして読み込む設定にする。テクスチャが無ければ何もしない(単色の地面になる)。
    /// </summary>
    static void LoadGroundTextures(GreenhouseGenerator gen)
    {
        const string folder = Dir + "/Textures/Downloaded/Ground";
        var listPath = folder + "/ground_textures.json";
        if (!File.Exists(listPath))
        {
            Debug.LogWarning($"[GreenhouseBuilder] {listPath} が無いので地面は単色(download_ground_textures.py を実行すると写真テクスチャになる)");
            return;
        }
        AssetDatabase.Refresh();
        // 中身は {"Ground036": 1.5, ...} の形(1 行 1 種類)。
        var entries = System.Text.RegularExpressions.Regex.Matches(File.ReadAllText(listPath), "\"(\\w+)\"\\s*:\\s*([0-9.]+)");
        var colors = new System.Collections.Generic.List<Texture2D>();
        var normals = new System.Collections.Generic.List<Texture2D>();
        var sizes = new System.Collections.Generic.List<float>();
        foreach (System.Text.RegularExpressions.Match m in entries)
        {
            var id = m.Groups[1].Value;
            var normalPath = $"{folder}/{id}_NormalGL.jpg";
            var importer = (TextureImporter)AssetImporter.GetAtPath(normalPath);
            if (importer.textureType != TextureImporterType.NormalMap)
            {
                importer.textureType = TextureImporterType.NormalMap;
                importer.SaveAndReimport();
            }
            colors.Add(AssetDatabase.LoadAssetAtPath<Texture2D>($"{folder}/{id}_Color.jpg"));
            normals.Add(AssetDatabase.LoadAssetAtPath<Texture2D>(normalPath));
            sizes.Add(float.Parse(m.Groups[2].Value, System.Globalization.CultureInfo.InvariantCulture));
        }
        // 地面の材質にも法線マップを付けておく(ビルドで URP が法線マップ付きのシェーダーの版を除かないように)。
        if (normals.Count > 0)
        {
            gen.GroundMaterial.SetTexture("_BumpMap", normals[0]);
            gen.GroundMaterial.EnableKeyword("_NORMALMAP");
            EditorUtility.SetDirty(gen.GroundMaterial);
        }
        gen.GroundColors = colors.ToArray();
        gen.GroundNormals = normals.ToArray();
        gen.GroundSizes = sizes.ToArray();
        Debug.Log($"[GreenhouseBuilder] ground textures: {colors.Count}");
    }

    static Material Lit(string name, Color color, float smoothness, bool twoSided = false, float metallic = 0f)
    {
        var m = new Material(Shader.Find("Universal Render Pipeline/Lit"));
        m.SetColor("_BaseColor", color);
        m.SetFloat("_Smoothness", smoothness);
        m.SetFloat("_Metallic", metallic);
        if (twoSided)
        {
            m.SetFloat("_Cull", 0f);
            m.doubleSidedGI = true;
        }
        AssetDatabase.CreateAsset(m, $"{Dir}/Materials/{name}.mat");
        return m;
    }

    /// <summary>
    /// Web のデモのビルドを、場面の作り方の版と設定を決めて作る(バッチ用。モデルごとに、そのモデルを学習した場面のビルドを作るため)。
    /// シーンの生成器の SceneVersion と、デモの場面の設定の候補(GreenhouseDemo.ParamSets)を一時的に書き換えて保存し、
    /// ExperimentBuilds.BuildWeb でビルドしてから元に戻す。
    ///     Unity.exe -batchmode -quit -projectPath ... -executeMethod GreenhouseBuilder.BuildWebVariant
    ///               -scene &lt;ScenePath&gt; -output &lt;出力先&gt; -sceneVersion 3 [-sceneParams &lt;{"items": [SceneParams, ...]} の JSON のファイル&gt;]
    /// </summary>
    public static void BuildWebVariant()
    {
        var scene = EditorSceneManager.OpenScene(ScenePath);
        var gen = UnityEngine.Object.FindFirstObjectByType<GreenhouseGenerator>();
        var demo = UnityEngine.Object.FindFirstObjectByType<GreenhouseDemo>();
        var (version, sets) = (gen.SceneVersion, demo.ParamSets);
        gen.SceneVersion = int.Parse(GetArg("-sceneVersion") ?? "1");
        var json = GetArg("-sceneParams");
        demo.ParamSets = json != null ? JsonUtility.FromJson<ParamSetList>(File.ReadAllText(json)).items : new SceneParams[0];
        Debug.Log($"[GreenhouseBuilder] scene version {gen.SceneVersion}, {demo.ParamSets.Length} param sets");
        EditorUtility.SetDirty(gen);
        EditorUtility.SetDirty(demo);
        EditorSceneManager.SaveScene(scene);
        try
        {
            ExperimentBuilds.BuildWeb();
        }
        finally
        {
            // ビルドの間にシーンが読み込み直されて、上の gen・demo は使えなくなるので、開き直して戻す
            scene = EditorSceneManager.OpenScene(ScenePath);
            gen = UnityEngine.Object.FindFirstObjectByType<GreenhouseGenerator>();
            demo = UnityEngine.Object.FindFirstObjectByType<GreenhouseDemo>();
            (gen.SceneVersion, demo.ParamSets) = (version, sets);
            EditorUtility.SetDirty(gen);
            EditorUtility.SetDirty(demo);
            EditorSceneManager.SaveScene(scene);
        }
    }

    [Serializable]
    class ParamSetList
    {
        public SceneParams[] items;
    }

    static string GetArg(string name)
    {
        var args = Environment.GetCommandLineArgs();
        for (var i = 0; i + 1 < args.Length; i++)
            if (args[i] == name) return args[i + 1];
        return null;
    }
}
