using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// ハイワイヤー栽培のトマト温室を、乱数の種(seed)から毎回作り直す。
///
/// 場面の作り:
/// - 植物の列は x の向きに伸び、z = 0 / 0.5 などの 2 列 1 組で並ぶ。列の間の通路にカメラを置く。
/// - 各株は茎(高さ 2.4 m 程度)、葉(下の方は摘葉して無い)、果房(下ほど熟した実)からなる。
/// - 果房は通路の側を向いて出る(2 列 1 組の手前の列は -z、奥の列は +z)。
/// - 茎・果柄・ヘタは株ごとに 1 つのメッシュ、葉も株ごとに 1 つのメッシュにまとめる(描画を軽くするため)。
///   実だけは 1 個ずつ別の GameObject にする(インスタンスマスクの番号を 1 個ずつ割り当てるため)。
/// </summary>
public partial class GreenhouseGenerator : MonoBehaviour
{
    [Header("材質")]
    public Material[] FruitMaterials;  // 熟度の順(緑 → 赤)
    public Material[] LeafMaterials;
    public Material StemMaterial;
    public Material GroundMaterial;
    public Material StructureMaterial;
    public Material PipeMaterial;
    public Material SlabMaterial;
    public Material StringMaterial;

    [Header("場面")]
    public int Seed = 1;
    public float[] RowZ = { 0f, 0.5f, 2.1f, 2.6f, 4.2f, 4.7f };
    public float RowHalfLength = 4f;
    public float PlantSpacing = 0.5f;

    /// <summary>
    /// 実を付ける列の数(手前から)。奥の列の実は遠くて小さく(32×32 画素以上のものが無かった)、数も多すぎる
    /// (奥の列にも付けると 1 フレームに約 970 個)ため、奥の列の株は葉と茎だけにする。
    /// </summary>
    public int FruitRows = 1;

    /// <summary>
    /// 場面の作り方の版。
    /// - 1: 手前の FruitRows 列だけに実を付け、カメラは一番手前の通路から列にほぼ向かい合って撮る
    /// - 2: 実を付ける列を無作為に選び(1 列が半分、2〜3 列が半分、実のない場面が EmptyProb)、カメラは実の列の両側の
    ///      どちらかの通路から、列に垂直な向きから 0〜75° ずらして撮る。CloseUpProb の割合で実 1 個の 0.1〜0.3 m 手前から、
    ///      FarProb の割合で列の端の外から通路に沿って遠くを撮る。実の材質の環境の反射(空の映り込み)を切る
    ///      (空が実全体に映り込み、半透明の膜のように見えたため。太陽のハイライトは残る)
    /// - 3: 版 2 に加えて、実と葉の見た目の幅を広げ、花・つぼみ・収穫後のヘタ・丸まった葉を足す(GreenhouseGeneratorV3.cs)
    /// </summary>
    public int SceneVersion = 1;
    public float EmptyProb = 0.05f;
    public float CloseUpProb = 0.15f;

    public float FarProb = 0.1f;

    /// <summary>版 3 以上の場面の、外から決める設定(段 2 のエージェント。既定値は版 3 の作り方)。</summary>
    public SceneParams P = new SceneParams();

    // 版 3 以上は P の値、版 2 は上の値を使う(版 2 の場面を変えないため)。
    float EmptyP => SceneVersion >= 3 ? P.empty_prob : EmptyProb;
    float CloseUpP => SceneVersion >= 3 ? P.closeup_prob : CloseUpProb;
    float FarP => SceneVersion >= 3 ? P.far_prob : FarProb;
    float OneRowP => SceneVersion >= 3 ? P.one_row_prob : 0.5f;

    /// <summary>版 3 以上で P.v が 0 以上ならその値、それ以外は a〜b の乱数(版 2・3 と同じ乱数の引き方)。</summary>
    float ValueOr(float v, System.Random rng, float a, float b) => SceneVersion >= 3 && v >= 0f ? v : Range(rng, a, b);

    /// <summary>直前の場面で実を付けた列の番号。</summary>
    public readonly List<int> FruitRowList = new List<int>();

    public Camera TargetCamera;
    public Light Sun;

    [Header("地面の写真テクスチャ(download_ground_textures.py で取得。無ければ単色の地面)")]
    public Texture2D[] GroundColors;
    public Texture2D[] GroundNormals;
    public float[] GroundSizes;  // テクスチャ 1 枚が表す実際の大きさ [m]

    /// <summary>直前の場面の地面の種類(ambientCG の番号。写真テクスチャが無いときは plain)。</summary>
    public string GroundName { get; private set; } = "plain";

    /// <summary>直前の場面の天候。</summary>
    public string Weather { get; private set; } = "sunny";

    static readonly string[] WeatherNames = { "sunny", "cloudy", "rainy", "dawn_dusk", "night_lamp" };
    Material groundMat, skyMat;
    float groundSmoothness;

    /// <summary>直前に作った実(番号順)。</summary>
    public readonly List<TomatoInstance> Fruits = new List<TomatoInstance>();

    /// <summary>直前に作った描画物すべて(実も含む)。正解画像の描画に使う。</summary>
    public readonly List<Renderer> Renderers = new List<Renderer>();

    readonly List<Mesh> createdMeshes = new List<Mesh>();
    Transform root;
    Mesh cylinder;
    Mesh[] tomatoShapes;
    float[] tomatoTop, tomatoBottom;
    Mesh[] calyxShapes;

    void Start()
    {
        Generate(Seed);
        RandomizeView(Seed);
    }

    void Update()
    {
        // 再生中にスペースキーで別の場面を作る(見た目の確認用)。
        if (Input.GetKeyDown(KeyCode.Space))
        {
            Seed++;
            Generate(Seed);
            RandomizeView(Seed);
        }
    }

    /// <summary>前の場面を消して、seed から場面を作り直す。</summary>
    public void Generate(int seed)
    {
        Clear();
        var rng = MakeRng(seed, 0);
        root = new GameObject("Generated").transform;
        root.SetParent(transform, false);

        cylinder = Keep(ProceduralMeshes.Cylinder());
        if (SceneVersion >= 3) CreateShapesV3(rng);
        else CreateShapes(rng);

        BuildStructure(rng);
        ChooseFruitRows(seed);
        for (var r = 0; r < RowZ.Length; r++)
        {
            var aisleDir = FaceDir(r);
            for (var x = -RowHalfLength; x <= RowHalfLength + 1e-3f; x += PlantSpacing)
            {
                var px = x + Range(rng, -0.08f, 0.08f);
                var basePos = new Vector3(px, 0.15f, RowZ[r] + Range(rng, -0.04f, 0.04f));
                if (SceneVersion >= 3) BuildPlantV3(rng, basePos, aisleDir, FruitRowList.Contains(r));
                else BuildPlant(rng, basePos, aisleDir, FruitRowList.Contains(r));
            }
        }
    }

    /// <summary>実とヘタの形(版 1・2)。数種類だけ作り、使い回す。</summary>
    void CreateShapes(System.Random rng)
    {
        tomatoShapes = new Mesh[12];
        tomatoTop = new float[12];
        tomatoBottom = new float[12];
        for (var i = 0; i < tomatoShapes.Length; i++)
            tomatoShapes[i] = Keep(ProceduralMeshes.Tomato(rng, out tomatoTop[i], out tomatoBottom[i]));
        calyxShapes = new Mesh[6];
        for (var i = 0; i < calyxShapes.Length; i++)
            calyxShapes[i] = Keep(ProceduralMeshes.Calyx(rng));
    }

    /// <summary>
    /// 実を付ける列を決める。版 2 は場面の乱数(stream 0)とは別の乱数で選ぶ
    /// (版 1 の場面の乱数の並びを変えないため)。
    /// </summary>
    void ChooseFruitRows(int seed)
    {
        FruitRowList.Clear();
        if (SceneVersion < 2)
        {
            for (var r = 0; r < FruitRows; r++) FruitRowList.Add(r);
            return;
        }
        var rng = MakeRng(seed, 1000);
        var u = rng.NextDouble();
        if (u < EmptyP) return;
        var n = u < EmptyP + OneRowP * (1 - EmptyP) ? 1 : 2 + rng.Next(2);
        var rows = new List<int>();
        for (var r = 0; r < RowZ.Length; r++) rows.Add(r);
        for (var i = 0; i < n; i++)
        {
            var k = rng.Next(rows.Count);
            FruitRowList.Add(rows[k]);
            rows.RemoveAt(k);
        }
    }

    Material[] fruitMatsNoEnv;

    /// <summary>版に合う実の材質(版 2 からは環境の反射を切った複製)。</summary>
    Material[] FruitMats()
    {
        if (SceneVersion < 2) return FruitMaterials;
        if (fruitMatsNoEnv == null)
            fruitMatsNoEnv = System.Array.ConvertAll(FruitMaterials, m =>
            {
                var c = new Material(m) { name = m.name + "_NoEnvRefl" };
                c.SetFloat("_EnvironmentReflections", 0f);
                c.EnableKeyword("_ENVIRONMENTREFLECTIONS_OFF");
                return c;
            });
        return fruitMatsNoEnv;
    }

    /// <summary>列 r の株が向く通路の向き。2 列 1 組の手前(偶数番目)の列は -z の通路、奥の列は +z の通路を向く。</summary>
    static Vector3 FaceDir(int r) => r % 2 == 0 ? Vector3.back : Vector3.forward;

    int NearestRow(float z)
    {
        var best = 0;
        for (var r = 1; r < RowZ.Length; r++)
            if (Mathf.Abs(RowZ[r] - z) < Mathf.Abs(RowZ[best] - z)) best = r;
        return best;
    }

    /// <summary>
    /// seed から乱数を作る。System.Random に連番の seed をそのまま渡すと、最初の方の乱数が seed 間で似る
    /// (天候が 2 種類の交互になった)ため、splitmix64 で seed をかき混ぜてから渡す。
    /// stream は用途ごとに別の乱数にするための番号(0 = 場面、1 = カメラと天候)。
    /// </summary>
    public static System.Random MakeRng(int seed, int stream)
    {
        var z = (ulong)(uint)seed * 0x9E3779B97F4A7C15UL + (ulong)stream * 0xD1B54A32D192ED03UL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
        return new System.Random((int)(z ^ (z >> 31)));
    }

    /// <summary>カメラ(版 1 は一番手前の通路の中、z &lt; 0)と天候を seed から決める。</summary>
    /// <param name="attempt">撮り直しの回数(0 から)。回数ごとに別のカメラ位置・天候になる。</param>
    public void RandomizeView(int seed, int attempt = 0)
    {
        var rng = MakeRng(seed, 1 + attempt);
        if (TargetCamera != null && SceneVersion >= 2)
            PlaceCameraV2(rng);
        else if (TargetCamera != null)
        {
            var pos = new Vector3(Range(rng, -2f, 2f), Range(rng, 0.6f, 1.8f), Range(rng, -1.1f, -0.45f));
            var target = new Vector3(pos.x + Range(rng, -0.8f, 0.8f), Range(rng, 0.5f, 1.6f), Range(rng, 0f, 0.3f));
            TargetCamera.transform.SetPositionAndRotation(pos, Quaternion.LookRotation(target - pos, Vector3.up));
            TargetCamera.fieldOfView = Range(rng, 50f, 70f);
        }
        if (Sun != null) ApplyWeather(rng);
    }

    /// <summary>
    /// 版 2 のカメラ。
    /// - ドアップ(CloseUpProb): 実を 1 個選び、その列が向く通路の側から、水平 ±80°・上下 ±40° ずらした向きの
    ///   0.1〜0.3 m 手前に置き、実の近く(距離の ±30% ずらした点)を見る(実のない場面では遠景か普通の構図にする)
    /// - 遠景(FarProb): 通路の 1 つの、列の端の外 1〜6 m・高さ 0.8〜2.5 m から、通路に沿って(水平 ±25°)4〜9 m 先を見る
    /// - それ以外: 実の列(実のない場面はどれかの列)を 1 つ選び、列の両側の通路のどちらかに置く。株が向く側は列から 0.45〜1.1 m、
    ///   裏側は組のもう 1 列の向こうの通路で同じ距離。向きは列に垂直な向きから水平に ±75° ずらし、列の面の上の高さ 0.5〜1.6 m の点を見る
    /// </summary>
    void PlaceCameraV2(System.Random rng)
    {
        var cam = TargetCamera.transform;
        TargetCamera.fieldOfView = ValueOr(P.fov, rng, 50f, 70f);
        var u = rng.NextDouble();
        if (u >= CloseUpP && u < CloseUpP + FarP)
        {
            // 遠景: 実の列が向く通路の、列の端の外 1〜6 m・高さ 0.8〜2.5 m から、通路に沿って(水平 ±25°)奥を見る
            var aisles = new List<float> { RowZ[0] - 0.8f };
            for (var k = 1; k + 1 < RowZ.Length; k += 2) aisles.Add(0.5f * (RowZ[k] + RowZ[k + 1]));
            aisles.Add(RowZ[RowZ.Length - 1] + 0.8f);
            var side = rng.NextDouble() < 0.5 ? -1f : 1f;
            // 通路は、実を付けた列の 1 つが向く通路(実のない場面はどれか)。aisles[i] には列 2i-1 と 2i が向く
            var fr = FruitRowList.Count > 0 ? FruitRowList[rng.Next(FruitRowList.Count)] : -1;
            var az = fr < 0 ? aisles[rng.Next(aisles.Count)] : aisles[(fr + 1) / 2];
            var fp = new Vector3(side * (RowHalfLength + Range(rng, 1f, 6f)), Range(rng, 0.8f, 2.5f), az + Range(rng, -0.3f, 0.3f));
            var fdir = Quaternion.Euler(0f, Range(rng, -25f, 25f), 0f) * new Vector3(-side, 0f, 0f);
            var ft = fp + fdir * Range(rng, 4f, 9f);
            ft.y = Range(rng, 0.5f, 1.6f);
            cam.SetPositionAndRotation(fp, Quaternion.LookRotation(ft - fp, Vector3.up));
            return;
        }
        if (Fruits.Count > 0 && u < CloseUpP)
        {
            var f = Fruits[rng.Next(Fruits.Count)];
            var center = 0.5f * (f.Calyx + f.Blossom);
            var dir = Quaternion.Euler(Range(rng, -40f, 40f), Range(rng, -80f, 80f), 0f) * FaceDir(NearestRow(center.z));
            var dist = Range(rng, 0.1f, 0.3f);
            var pos = center + dir * dist;
            var look = center + 0.3f * dist * new Vector3(Range(rng, -1f, 1f), Range(rng, -1f, 1f), Range(rng, -1f, 1f));
            cam.SetPositionAndRotation(pos, Quaternion.LookRotation(look - pos, Vector3.up));
            return;
        }
        var r = FruitRowList.Count > 0 ? FruitRowList[rng.Next(FruitRowList.Count)] : rng.Next(RowZ.Length);
        var front = rng.NextDouble() < 0.5;
        var n = FaceDir(r) * (front ? 1f : -1f);  // 列からカメラの通路への向き
        var d = ValueOr(P.cam_dist, rng, 0.45f, 1.1f) + (front ? 0f : Mathf.Abs(RowZ[r ^ 1] - RowZ[r]));
        var px = Range(rng, -2f, 2f);
        var p = new Vector3(px, ValueOr(P.cam_height, rng, 0.6f, 1.8f), RowZ[r] + n.z * d);
        var yaw = Range(rng, -75f, 75f);
        var target = p + Quaternion.Euler(0f, yaw, 0f) * -n * (d / Mathf.Cos(yaw * Mathf.Deg2Rad));
        target.y = Range(rng, 0.5f, 1.6f);
        cam.SetPositionAndRotation(p, Quaternion.LookRotation(target - p, Vector3.up));
    }

    /// <summary>
    /// 天候を 1 つ選び、太陽(夜はランプ)・空・霧・環境光・地面の濡れを合わせる。
    /// - sunny      : 強い直射光、はっきりした影
    /// - cloudy     : 弱く拡散した光、薄い影、灰色の空、薄い霞
    /// - rainy      : 曇りより暗く霞が濃い。地面が濡れて光沢が出る
    /// - dawn_dusk  : 低い太陽、暖色の光、長い影
    /// - night_lamp : 夜の補光(高圧ナトリウムランプのオレンジ色の光を真上から)。空は暗い
    /// </summary>
    void ApplyWeather(System.Random rng)
    {
        Weather = WeatherNames[SceneVersion >= 3 && P.weather != null && P.weather.Length == WeatherNames.Length
            ? Pick(rng, P.weather) : rng.Next(WeatherNames.Length)];
        // 空の材質はアセットを書き換えないよう、実行時の複製を使う。
        if (skyMat == null && RenderSettings.skybox != null)
        {
            skyMat = new Material(RenderSettings.skybox);
            RenderSettings.skybox = skyMat;
        }
        float elevation = Range(rng, 25f, 70f), intensity, shadow, exposure, haze = 0f, smooth = groundSmoothness;
        Color light = new Color(1f, 0.97f, 0.92f), tint = new Color(0.5f, 0.5f, 0.5f);
        switch (Weather)
        {
            case "sunny":
                intensity = Range(rng, 1.4f, 2.4f); shadow = 1f; exposure = Range(rng, 1.1f, 1.5f);
                break;
            case "cloudy":
                intensity = Range(rng, 0.25f, 0.6f); shadow = Range(rng, 0.15f, 0.4f); exposure = Range(rng, 0.7f, 1f);
                tint = new Color(0.62f, 0.62f, 0.62f); haze = Range(rng, 0.005f, 0.02f);
                break;
            case "rainy":
                intensity = Range(rng, 0.1f, 0.3f); shadow = 0.1f; exposure = Range(rng, 0.4f, 0.7f);
                tint = new Color(0.55f, 0.56f, 0.58f); haze = Range(rng, 0.02f, 0.05f); smooth = Range(rng, 0.55f, 0.8f);
                break;
            case "dawn_dusk":
                elevation = Range(rng, 4f, 14f); intensity = Range(rng, 0.8f, 1.5f); shadow = 1f; exposure = Range(rng, 0.8f, 1.2f);
                light = new Color(1f, Range(rng, 0.6f, 0.75f), Range(rng, 0.38f, 0.5f));
                break;
            default:  // night_lamp
                elevation = Range(rng, 80f, 90f); intensity = Range(rng, 0.8f, 1.4f); shadow = Range(rng, 0.5f, 0.8f); exposure = 0.03f;
                light = new Color(1f, 0.62f, 0.3f);
                break;
        }
        Sun.transform.rotation = Quaternion.Euler(elevation, Range(rng, 0f, 360f), 0f);
        Sun.intensity = intensity * (SceneVersion >= 3 ? P.sun_scale : 1f);
        Sun.color = light;
        Sun.shadowStrength = shadow;
        if (skyMat != null)
        {
            skyMat.SetFloat("_Exposure", exposure);
            skyMat.SetColor("_SkyTint", tint);
            skyMat.SetFloat("_AtmosphereThickness", Weather == "cloudy" || Weather == "rainy" ? Range(rng, 1.8f, 2.5f) : Range(rng, 0.8f, 1.2f));
        }
        RenderSettings.fog = haze > 0f;
        RenderSettings.fogMode = FogMode.Exponential;
        RenderSettings.fogDensity = haze;
        RenderSettings.fogColor = Weather == "rainy" ? new Color(0.5f, 0.52f, 0.55f) : new Color(0.72f, 0.73f, 0.75f);
        // 夜はランプの色の弱い環境光、それ以外は空からの環境光。
        RenderSettings.ambientMode = Weather == "night_lamp" ? AmbientMode.Flat : AmbientMode.Skybox;
        RenderSettings.ambientLight = new Color(0.12f, 0.08f, 0.05f);
        if (groundMat != null) groundMat.SetFloat("_Smoothness", smooth);
        DynamicGI.UpdateEnvironment();
    }

    void Clear()
    {
        Fruits.Clear();
        Renderers.Clear();
        if (root != null) DestroyObject(root.gameObject);
        // 保存し直したシーンなどに残っている生成物も消す。
        var old = transform.Find("Generated");
        while (old != null)
        {
            DestroyObject(old.gameObject);
            old = transform.Find("Generated");
        }
        foreach (var m in createdMeshes) DestroyObject(m);
        createdMeshes.Clear();
        if (groundMat != null) DestroyObject(groundMat);
    }

    static void DestroyObject(Object o)
    {
        if (Application.isPlaying)
        {
            if (o is GameObject g) g.transform.SetParent(null);  // 同じフレーム内の Find に掛からないようにする
            Destroy(o);
        }
        else DestroyImmediate(o);
    }

    Mesh Keep(Mesh m)
    {
        createdMeshes.Add(m);
        return m;
    }

    /// <summary>地面・柱・梁・暖房管・培地(白い袋)・奥の壁。</summary>
    void BuildStructure(System.Random rng)
    {
        // 地面: 写真テクスチャを 1 つ選び、縮尺・ずらし・90 度単位の回転・明るさを乱数で変える。
        groundMat = new Material(GroundMaterial);
        groundSmoothness = Range(rng, 0.05f, 0.3f);
        GroundName = "plain";
        var g = GroundColors != null && GroundColors.Length > 0 ? rng.Next(GroundColors.Length) : -1;
        if (g >= 0 && GroundColors[g] != null)
        {
            GroundName = GroundColors[g].name.Replace("_Color", "");
            groundMat.SetTexture("_BaseMap", GroundColors[g]);
            groundMat.SetTexture("_BumpMap", GroundNormals[g]);
            groundMat.EnableKeyword("_NORMALMAP");
            groundMat.SetFloat("_BumpScale", Range(rng, 0.6f, 1.2f));
            var tile = 40f / (GroundSizes[g] * Range(rng, 0.7f, 1.4f));
            groundMat.SetTextureScale("_BaseMap", new Vector2(tile, tile));
            groundMat.SetTextureOffset("_BaseMap", new Vector2((float)rng.NextDouble(), (float)rng.NextDouble()));
            var b = Range(rng, 0.75f, 1.15f);
            groundMat.SetColor("_BaseColor", new Color(b * Range(rng, 0.95f, 1.05f), b, b * Range(rng, 0.95f, 1.05f)));
        }
        AddBox("Ground", new Vector3(0f, -0.05f, 3f), new Vector3(40f, 0.1f, 40f), groundMat);
        Renderers[Renderers.Count - 1].transform.rotation = Quaternion.Euler(0f, 90f * rng.Next(4), 0f);
        for (var r = 0; r < RowZ.Length; r++)
            AddBox("Slab", new Vector3(0f, 0.07f, RowZ[r]), new Vector3(2f * RowHalfLength + 1f, 0.1f, 0.22f), SlabMaterial);

        // 通路(手前の列の前、2 組の間)の暖房管 2 本。
        var aisles = new List<float> { RowZ[0] - 0.8f };
        for (var r = 1; r + 1 < RowZ.Length; r += 2) aisles.Add(0.5f * (RowZ[r] + RowZ[r + 1]));
        foreach (var z in aisles)
            foreach (var dz in new[] { -0.2f, 0.2f })
            {
                var a = new Vector3(-RowHalfLength - 1f, 0.12f, z + dz);
                var b = new Vector3(RowHalfLength + 1f, 0.12f, z + dz);
                AddMesh("Pipe", cylinder, ProceduralMeshes.Segment(a, b, 0.025f), PipeMaterial);
            }

        for (var x = -8f; x <= 8f; x += 4f)
            for (var r = 0; r < RowZ.Length; r += 2)
            {
                var z = 0.5f * (RowZ[r] + RowZ[r + 1]);
                AddBox("Post", new Vector3(x, 2f, z), new Vector3(0.08f, 4f, 0.08f), StructureMaterial);
            }
        for (var r = 0; r < RowZ.Length; r += 2)
        {
            var z = 0.5f * (RowZ[r] + RowZ[r + 1]);
            AddBox("Gutter", new Vector3(0f, 4f, z), new Vector3(20f, 0.12f, 0.25f), StructureMaterial);
            // 茎を吊る針金(高さ 3.5 m)。
            AddBox("Wire", new Vector3(0f, 3.5f, RowZ[r]), new Vector3(20f, 0.01f, 0.01f), StructureMaterial);
            AddBox("Wire", new Vector3(0f, 3.5f, RowZ[r + 1]), new Vector3(20f, 0.01f, 0.01f), StructureMaterial);
        }
        AddBox("BackWall", new Vector3(0f, 2f, 8f), new Vector3(20f, 4f, 0.1f), StructureMaterial);
    }

    /// <summary>1 株(茎・葉・果房・実・吊り紐)を作る。</summary>
    void BuildPlant(System.Random rng, Vector3 basePos, Vector3 aisleDir, bool withFruit)
    {
        var stem = new List<CombineInstance>();
        var leaves = new List<CombineInstance>();

        // 茎: 下から上へ、少しずつ揺らぎながら伸びる折れ線。
        var stemPts = new List<Vector3> { basePos };
        var drift = new Vector3(Range(rng, -0.02f, 0.02f), 0f, Range(rng, -0.02f, 0.02f));
        const float topY = 2.4f, step = 0.15f;
        while (stemPts[stemPts.Count - 1].y < topY)
        {
            var last = stemPts[stemPts.Count - 1];
            drift += new Vector3(Range(rng, -0.012f, 0.012f), 0f, Range(rng, -0.012f, 0.012f));
            drift *= 0.9f;
            stemPts.Add(last + Vector3.up * step + drift);
        }
        const float stemRadius = 0.0065f;
        for (var i = 0; i + 1 < stemPts.Count; i++)
            stem.Add(Part(cylinder, ProceduralMeshes.Segment(stemPts[i], stemPts[i + 1], stemRadius)));
        // 吊り紐(茎の先から針金まで)。
        var top = stemPts[stemPts.Count - 1];
        AddMesh("String", cylinder, ProceduralMeshes.Segment(top, new Vector3(top.x, 3.5f, top.z), 0.0015f), StringMaterial);

        // 葉: 下の方は摘葉済み。137.5 度ずつ回りながら付く。
        var angle = Range(rng, 0f, 360f);
        for (var h = basePos.y + Range(rng, 0.85f, 1.1f); h < topY - 0.05f; h += Range(rng, 0.18f, 0.26f))
        {
            angle += 137.5f;
            BuildLeaf(rng, StemAt(stemPts, h), Quaternion.Euler(0f, angle, 0f) * Vector3.forward, stem, leaves);
        }

        // 果房: 下ほど熟している。
        for (var h = basePos.y + Range(rng, 0.3f, 0.45f); withFruit && h < 1.95f; h += Range(rng, 0.22f, 0.3f))
        {
            var dir = Quaternion.Euler(0f, Range(rng, -60f, 60f), 0f) * aisleDir;
            var baseRipeness = Mathf.Clamp01(1.15f - (h - 0.45f) / 1.0f + Range(rng, -0.15f, 0.15f));
            BuildTruss(rng, StemAt(stemPts, h), dir, baseRipeness, stem);
        }

        AddCombined("Stem", stem, StemMaterial);
        if (leaves.Count > 0)
            AddCombined("Leaves", leaves, LeafMaterials[rng.Next(LeafMaterials.Length)]);
    }

    /// <summary>複葉 1 枚。葉軸は上に少し伸びてから垂れ、小葉が左右対に付き、先に 1 枚付く。</summary>
    void BuildLeaf(System.Random rng, Vector3 start, Vector3 dir, List<CombineInstance> stem, List<CombineInstance> leaves)
    {
        var length = Range(rng, 0.35f, 0.5f);
        var side = Vector3.Cross(Vector3.up, dir).normalized;
        System.Func<float, Vector3> rachis = t =>
            start + dir * (length * t) + Vector3.up * (length * (0.35f * t - 0.55f * t * t));
        const int segments = 6;
        for (var i = 0; i < segments; i++)
            stem.Add(Part(cylinder, ProceduralMeshes.Segment(rachis((float)i / segments), rachis((float)(i + 1) / segments), 0.003f)));

        var leaflet = Keep(ProceduralMeshes.Leaflet(Range(rng, 0.4f, 0.55f), Range(rng, 0.1f, 0.25f), Range(rng, 0.15f, 0.4f)));
        foreach (var t in new[] { 0.3f, 0.55f, 0.8f })
        {
            var p = rachis(t);
            var tangent = (rachis(t + 0.02f) - p).normalized;
            var size = length * Range(rng, 0.3f, 0.4f) * (1.1f - 0.3f * t);
            foreach (var s in new[] { -1f, 1f })
            {
                var d = (side * s + tangent * 0.6f + Vector3.up * Range(rng, -0.1f, 0.2f)).normalized;
                leaves.Add(Part(leaflet, Matrix4x4.TRS(p, Quaternion.LookRotation(d, Vector3.up) * Quaternion.Euler(0f, 0f, Range(rng, -20f, 20f)), Vector3.one * size)));
            }
        }
        var end = rachis(1f);
        var endDir = (end - rachis(0.98f)).normalized;
        leaves.Add(Part(leaflet, Matrix4x4.TRS(end, Quaternion.LookRotation(endDir, Vector3.up), Vector3.one * length * 0.35f)));
    }

    /// <summary>
    /// 果房 1 つ。果房の軸(花梗)が茎から通路側へ出て、そこに 3〜6 個の実が果柄で吊り下がる。
    /// 実は付け根に近い(元の)方ほど熟している。
    /// 実の数は nMin 以上 nMax 未満、半径は rMin〜rMax [m]。bare のときは収穫済みとして、ヘタと果柄だけを作る(版 3)。
    /// </summary>
    void BuildTruss(System.Random rng, Vector3 start, Vector3 dir, float baseRipeness, List<CombineInstance> stem,
                    int nMin = 3, int nMax = 7, float rMin = 0.026f, float rMax = 0.038f, bool bare = false)
    {
        var n = rng.Next(nMin, nMax);
        var side = Vector3.Cross(Vector3.up, dir).normalized;
        var p = start;
        var heading = dir;
        var points = new List<Vector3> { p };
        // 茎から少し上向きに出る。
        p += heading * 0.05f + Vector3.up * 0.02f;
        points.Add(p);
        for (var k = 0; k < n; k++)
        {
            var radius = Range(rng, rMin, rMax);
            // 隣の実と重ならないよう、半径に応じて先へ進める。
            heading = (Quaternion.Euler(0f, Range(rng, -15f, 15f), 0f) * heading).normalized;
            p += heading * (radius * 1.6f + 0.01f) - Vector3.up * (0.01f + 0.006f * k);
            points.Add(p);

            // 果柄の付け根(左右交互に少しずらす)と実の軸(ほぼ真上を向く)。
            var attach = p + side * ((k % 2 == 0 ? 1f : -1f) * radius * 0.5f);
            var axis = (Vector3.up + heading * Range(rng, -0.1f, 0.35f) + side * Range(rng, -0.25f, 0.25f)).normalized;
            var pedicelLength = Range(rng, 0.02f, 0.035f);
            var shape = rng.Next(tomatoShapes.Length);
            var calyxPoint = attach - axis * pedicelLength;
            var center = calyxPoint - axis * (tomatoTop[shape] * radius);
            var rotation = Quaternion.FromToRotation(Vector3.up, axis) * Quaternion.Euler(0f, Range(rng, 0f, 360f), 0f);

            stem.Add(Part(cylinder, ProceduralMeshes.Segment(calyxPoint, attach, 0.0018f)));
            stem.Add(Part(calyxShapes[rng.Next(calyxShapes.Length)], Matrix4x4.TRS(calyxPoint, rotation, Vector3.one * radius * 0.7f)));
            if (bare) continue;

            var ripeness = Mathf.Clamp01(baseRipeness + 0.12f * (1f - (float)k / n) + Range(rng, -0.05f, 0.05f));
            var go = new GameObject($"Tomato_{Fruits.Count + 1}");
            go.transform.SetParent(root, false);
            go.transform.SetPositionAndRotation(center, rotation);
            go.transform.localScale = Vector3.one * radius;
            go.AddComponent<MeshFilter>().sharedMesh = tomatoShapes[shape];
            var mr = go.AddComponent<MeshRenderer>();
            mr.sharedMaterial = SceneVersion >= 3 ? FruitMatV3(rng, ripeness) : FruitMats()[Mathf.RoundToInt(ripeness * (FruitMaterials.Length - 1))];
            var info = go.AddComponent<TomatoInstance>();
            info.Id = Fruits.Count + 1;
            info.Ripeness = ripeness;
            info.Radius = radius;
            info.Calyx = calyxPoint;
            info.Blossom = center + axis * (tomatoBottom[shape] * radius);
            info.Pedicel = calyxPoint + axis * Mathf.Min(0.015f, pedicelLength);
            info.Renderer = mr;
            Fruits.Add(info);
            Renderers.Add(mr);
        }
        for (var i = 0; i + 1 < points.Count; i++)
            stem.Add(Part(cylinder, ProceduralMeshes.Segment(points[i], points[i + 1], 0.003f)));
    }

    /// <summary>茎の折れ線上で高さ y の点。</summary>
    static Vector3 StemAt(List<Vector3> pts, float y)
    {
        for (var i = 0; i + 1 < pts.Count; i++)
            if (pts[i + 1].y >= y)
                return Vector3.Lerp(pts[i], pts[i + 1], Mathf.InverseLerp(pts[i].y, pts[i + 1].y, y));
        return pts[pts.Count - 1];
    }

    static CombineInstance Part(Mesh mesh, Matrix4x4 m) => new CombineInstance { mesh = mesh, transform = m };

    static float Range(System.Random rng, float a, float b) => a + (b - a) * (float)rng.NextDouble();

    /// <summary>重み w に比例する確率で番号を 1 つ選ぶ。</summary>
    static int Pick(System.Random rng, float[] w)
    {
        var total = 0f;
        foreach (var x in w) total += Mathf.Max(0f, x);
        var u = (float)rng.NextDouble() * total;
        for (var i = 0; i < w.Length; i++)
            if ((u -= Mathf.Max(0f, w[i])) < 0f) return i;
        return w.Length - 1;
    }

    void AddCombined(string name, List<CombineInstance> parts, Material mat)
    {
        var mesh = Keep(new Mesh { name = name, indexFormat = IndexFormat.UInt32 });
        mesh.CombineMeshes(parts.ToArray(), true, true);
        mesh.RecalculateBounds();
        AddMesh(name, mesh, Matrix4x4.identity, mat);
    }

    void AddBox(string name, Vector3 center, Vector3 size, Material mat)
    {
        var go = GameObject.CreatePrimitive(PrimitiveType.Cube);
        go.name = name;
        DestroyObject(go.GetComponent<Collider>());
        go.transform.SetParent(root, false);
        go.transform.position = center;
        go.transform.localScale = size;
        var mr = go.GetComponent<MeshRenderer>();
        mr.sharedMaterial = mat;
        Renderers.Add(mr);
    }

    void AddMesh(string name, Mesh mesh, Matrix4x4 m, Material mat)
    {
        var go = new GameObject(name);
        go.transform.SetParent(root, false);
        go.transform.SetPositionAndRotation(m.GetColumn(3), m.rotation);
        go.transform.localScale = m.lossyScale;
        go.AddComponent<MeshFilter>().sharedMesh = mesh;
        var mr = go.AddComponent<MeshRenderer>();
        mr.sharedMaterial = mat;
        Renderers.Add(mr);
    }
}
