using System;
using System.Collections;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// exp00011 の Web のデモ: test の物ごとに、選び方(ページのボタンで切り替える)が選んだ 6 つの視点を順にたどり、
/// 撮るたびに新しく表面と分かったボクセルを、物の隣に積み上げて見せる(Python の export_demo.py が書いた nbv_demo.json を再生する)。
/// 深度は 2 通り(右下の depth で切り替える。既定は estimated):
/// - estimated: 視点は、方策・貪欲法が推定の深度から作った観測で選んだもの(Python の書き出し。eval_recon.py --obs pred と同じ)。
///   ボクセルは、選んだ視点の RGB(256 px)をページの深度の推定(INT8 の ONNX を ONNX Runtime Web で動かす。NbvDepth.jslib)に通した深度から作る
/// - true: 視点もボクセルも正解の深度で求めたもの
/// 覆えた割合はどちらも、選んだ視点を正解の表面で数える(評価と同じ)。64 視点を先に全部見る貪欲法は正解を使うので estimated では選べない。
///
/// - 物は Python と同じ seed から同じ生成器で作る
/// - 小さな球: 64 個の候補の視点(灰色)と、撮った視点(撮った順の色)。撮った視点から物の中心へ線を引く
/// - 隣: 撮った順の色のボクセル(1 辺 3.75 cm)
/// - 左下: 今の視点から撮った画像と、その正解の深度・推定の深度(推定のときだけ)の色の画像。右下: 操作のボタン
/// 進め方は 3 つ: auto(6 枚撮ったら次の物へ)、stay(6 枚撮ったらその物で止まる)、step(ボタンか Space で 1 枚ずつ撮る)。
/// 物は Prev / Next / Replay のボタン(キーは P / N / R)で変える。
/// ボクセルの大きさは 6 段階(既定は 9.4 mm): 37.5 mm(32³。学習の観測と同じで、Python で書き出したもの)と、18.8・9.4・4.7・2.3・1.2 mm
/// (64³〜1024³)。細かい方は、この場で物の正解の深度(NbvCapture。学習のデータと同じ描き方)を 64 個の候補の視点で描いて作る
/// (深度の画像は 256 px、2.3 mm は 512 px、1.2 mm は 1024 px。覆えた割合の分母も 64 視点の全てから数える)。
/// カメラは 2 つ: orbit(物とボクセルの間を中心に 360 度回る)、free(左ドラッグで向き、WASD で移動、Q/E で上下、Shift で速く)。
/// 起動の引数に -streamPort があるとき(学習のデータを送るとき)は何もしない。
/// ページからは SendMessage("Demo", "SetPolicy", 選び方の id) で選び方を変える。
/// SetPlayMode("auto" / "stay" / "step")、SetFreeCamera("1" / "0")、PrevObject、NextObject、Replay も呼べる。
/// </summary>
public class NbvDemo : MonoBehaviour
{
    public NbvObjectGenerator Generator;
    public Camera ViewCam;
    public TextAsset Data;
    public Material VoxelMaterial;   // Lit(撮った順の色は複製して付ける)
    public Material MarkerMaterial;
    public NbvCapture Capture;       // 細かいボクセル用に正解の深度を描く
    public float StepSeconds = 1.2f;
    public float HoldSeconds = 2.5f;
    public float VoxelOffsetX = -1.5f;  // ボクセルを置く位置(物から x の向きにずらす) [m]
    public float OrbitDegPerSec = 15f;  // orbit のときの回る速さ [度/秒]
    public float MoveSpeed = 1.5f;      // free のときの移動の速さ [m/s]
    public float LookSpeed = 2f;        // free のときのマウスの動き 1 単位あたりの回転 [度]

    [Serializable] class Step { public int[] voxels; }
    [Serializable] class Run { public string method; public int[] views; public Step[] steps; public float[] coverage; public float[] coverage128; public float[] coverage256; public float move_m; }
    [Serializable] class Obj { public int seed; public Run[] runs; public Run[] runs_pred; }
    [Serializable] class Method { public string id; public string label; }
    [Serializable] class Demo { public int grid; public float[] lo; public float span; public float target_y; public float fov; public Method[] methods; public Method[] methods_pred; public Obj[] objects; }

#if UNITY_WEBGL && !UNITY_EDITOR
    [DllImport("__Internal")] static extern int NbvDepthStatus();
    [DllImport("__Internal")] static extern void NbvDepthRequest(int id, byte[] rgb, float[] outDepth, int n);
#else
    static int NbvDepthStatus() => 0;
    static void NbvDepthRequest(int id, byte[] rgb, float[] outDepth, int n) { }
#endif
    const int PredPx = 256;                     // 深度のモデルの入力の大きさ(学習と同じ)
    bool predDepth = true;                      // 既定は推定の深度
    readonly float[] depthBuf = new float[PredPx * PredPx];   // ページが推定の深度を書く(ガベージコレクションで動かない配列)
    int depthRequest, depthDone = -1;
    bool depthFailed;
    int[] predViewVoxels;                       // 今撮った視点の、推定の深度で表面としたボクセル
    readonly HashSet<int> predSeen = new HashSet<int>();
    readonly HashSet<int> pyPredSeen = new HashSet<int>();

    Demo demo;
    float[][] views;   // (64, 3) 方位角・仰角・距離
    string method;
    int objIndex, shown;  // shown = 今までに撮った枚数
    float fps, angle, yaw, pitch;
    static readonly string[] PlayModes = { "auto", "stay", "step" };
    int playMode = 1;      // 既定は stay(勝手に次の物へ進まない)
    bool freeCamera, stepRequested;
    // ボクセルの大きさ: 格子の数と、そのときに描く深度の画像の大きさ(0 番目は書き出したデータを使う)
    static readonly int[] Grids = { 32, 64, 128, 256, 512, 1024 };
    static readonly int[] DepthPx = { 0, 256, 256, 256, 512, 1024 };
    int level = 2;                   // 既定は 9.4 mm(37.5 mm では細部が見えないため)
    int[][] viewVoxels;              // 細かい格子で、候補の視点ごとに見える表面のボクセルの通し番号
    int fineTotal, fineProgress;     // 64 視点の全てで見える表面のボクセルの数、作り終えた視点の数
    readonly HashSet<int> fineSeen = new HashSet<int>();
    readonly List<float> fineCoverage = new List<float>();
    Camera shotCam;
    RenderTexture shotRT;
    Texture2D gtDepthTex, predDepthTex;   // 今の視点の正解の深度・推定の深度を色にした小さな画像(左下に撮った画像と並べる)
    bool hasPredDepth;                    // predDepthTex に今の視点の推定が入っているか
    const float DepthNear = 1.1f, DepthFar = 2.5f;   // 深度の画像の色の範囲 [m](視点は物の中心から 1.8 m、物は半径 0.6 m ほど)
    Mesh cube, sphere;
    Material[] stepMats;
    readonly List<GameObject> markers = new List<GameObject>();
    readonly List<Mesh> meshes = new List<Mesh>();
    Coroutine loop;

    static readonly Color[] StepColors =
    {
        new Color(0.20f, 0.45f, 0.95f), new Color(0.15f, 0.75f, 0.85f), new Color(0.30f, 0.80f, 0.35f),
        new Color(0.95f, 0.80f, 0.20f), new Color(0.95f, 0.50f, 0.15f), new Color(0.90f, 0.20f, 0.25f),
    };

    void Start()
    {
        if (Array.IndexOf(Environment.GetCommandLineArgs(), "-streamPort") >= 0)
        {
            enabled = false;
            return;
        }
        demo = JsonUtility.FromJson<Demo>(Data.text);
        views = ParseViews(Data.text);
        method = demo.methods[demo.methods.Length - 2].id;  // 既定は PPO(書き出しの順で、最後の 1 つ前)
        cube = Resources.GetBuiltinResource<Mesh>("Cube.fbx");
        sphere = Resources.GetBuiltinResource<Mesh>("New-Sphere.fbx");
        stepMats = new Material[StepColors.Length];
        for (var i = 0; i < stepMats.Length; i++)
        {
            stepMats[i] = new Material(VoxelMaterial);
            stepMats[i].SetColor("_BaseColor", StepColors[i]);
        }
        shotRT = new RenderTexture(256, 256, 24);
        gtDepthTex = new Texture2D(PredPx, PredPx, TextureFormat.RGBA32, false);
        predDepthTex = new Texture2D(PredPx, PredPx, TextureFormat.RGBA32, false);
        shotCam = new GameObject("ShotCam").AddComponent<Camera>();
        shotCam.fieldOfView = demo.fov;
        shotCam.aspect = 1f;
        shotCam.targetTexture = shotRT;
        shotCam.nearClipPlane = 0.05f;
        shotCam.cullingMask = ~(1 << 31);  // 印(層 31)は撮らない
        ViewCam.cullingMask = ~0;
        loop = StartCoroutine(Loop());
    }

    /// <summary>"views": [[az, el, dist], ...] は JsonUtility で読めないので、文字列から取り出す。</summary>
    static float[][] ParseViews(string text)
    {
        var start = text.IndexOf("\"views\":[[", StringComparison.Ordinal) + 9;
        var end = text.IndexOf("]]", start, StringComparison.Ordinal);
        var rows = text.Substring(start, end - start).Trim('[', ']').Split(new[] { "],[" }, StringSplitOptions.None);
        var outv = new float[rows.Length][];
        for (var i = 0; i < rows.Length; i++)
        {
            var parts = rows[i].Split(',');
            outv[i] = new float[3];
            for (var k = 0; k < 3; k++) outv[i][k] = float.Parse(parts[k], System.Globalization.CultureInfo.InvariantCulture);
        }
        return outv;
    }

    Vector3 ViewPosition(int v)
    {
        float az = views[v][0] * Mathf.Deg2Rad, el = views[v][1] * Mathf.Deg2Rad, d = views[v][2];
        return new Vector3(0, demo.target_y, 0) + d * new Vector3(Mathf.Cos(el) * Mathf.Sin(az), Mathf.Sin(el), Mathf.Cos(el) * Mathf.Cos(az));
    }

    /// <summary>今の選び方・深度の記録。estimated で 64 視点を先に全部見る貪欲法のときは無い(null)。</summary>
    Run CurrentRun()
    {
        foreach (var r in predDepth ? demo.objects[objIndex].runs_pred : demo.objects[objIndex].runs) if (r.method == method) return r;
        return null;
    }

    IEnumerator Loop()
    {
        while (true)
        {
            Generator.Generate(demo.objects[objIndex].seed);
            foreach (var m in markers) Destroy(m);
            markers.Clear();
            foreach (var m in meshes) Destroy(m);
            meshes.Clear();
            fineSeen.Clear();
            fineCoverage.Clear();
            predSeen.Clear();
            pyPredSeen.Clear();
            shown = 0;
            while (CurrentRun() == null) yield return null;   // estimated で選べない選び方: 選び方か深度が変わるまで待つ(画面に理由を出す)
            yield return null;  // 作った物の部品が描けるようになり、前の物が消える(Destroy はフレームの終わり)のを 1 フレーム待つ
            if (level > 0) yield return BuildViewVoxels();
            for (var v = 0; v < views.Length; v++) AddMarker(ViewPosition(v), 0.025f, new Color(0.55f, 0.55f, 0.55f));
            var run = CurrentRun();
            for (shown = 0; shown < run.views.Length;)
            {
                if (shown > 0) yield return WaitNextView();
                var pos = ViewPosition(run.views[shown]);
                shotCam.transform.position = pos;
                shotCam.transform.LookAt(new Vector3(0, demo.target_y, 0));
                AddMarker(pos, 0.06f, StepColors[shown]);
                AddLine(pos, new Vector3(0, demo.target_y, 0), StepColors[shown]);
                yield return ShotDepth();
                AddVoxels(shown);
                shown++;
            }
            if (predDepth && level == 0)  // 確かめ用: ブラウザの推定の深度で作った 32³ のボクセルと、Python が同じ INT8 の ONNX の深度で作ったもの
            {
                var common = new HashSet<int>(predSeen);
                common.IntersectWith(pyPredSeen);
                Debug.Log($"NBV pred voxels seed {demo.objects[objIndex].seed} {method}: unity {predSeen.Count} python {pyPredSeen.Count} common {common.Count}");
            }
            if (level > 0)  // 確かめ用: Python の細かい格子のキャッシュ(深度 256 px)で数えた値と比べられるよう、ブラウザの console に出す
            {
                var py = Grids[level] == 128 ? run.coverage128 : Grids[level] == 256 ? run.coverage256 : null;
                Debug.Log($"NBV coverage grid {Grids[level]} seed {demo.objects[objIndex].seed} {method}: unity {fineCoverage[fineCoverage.Count - 1]:F4}" +
                          (py != null && py.Length > 0 ? $" python {py[py.Length - 1]:F4}" : ""));
            }
            while (PlayModes[playMode] != "auto") yield return null;  // stay / step ではこの物で止まる
            yield return new WaitForSeconds(HoldSeconds);
            objIndex = (objIndex + 1) % demo.objects.Length;
        }
    }

    /// <summary>細かい格子で、64 個の候補の視点のそれぞれから見える表面のボクセルを作る(1 フレームに 1 視点)。</summary>
    IEnumerator BuildViewVoxels()
    {
        int g = Grids[level];
        Capture.Size = DepthPx[level];
        viewVoxels = new int[views.Length][];
        var union = new HashSet<int>();
        for (fineProgress = 0; fineProgress < views.Length; fineProgress++)
        {
            shotCam.transform.position = ViewPosition(fineProgress);
            shotCam.transform.LookAt(new Vector3(0, demo.target_y, 0));
            var (_, depth) = Capture.Render(shotCam, Generator, false);
            viewVoxels[fineProgress] = Voxelize(depth, Capture.Size, shotCam.cameraToWorldMatrix, g);
            union.UnionWith(viewVoxels[fineProgress]);
            yield return null;
        }
        fineTotal = union.Count;
    }

    /// <summary>深度の画像(行は下から、物以外は 0)の物の画素を 3D に戻し、入る格子 g³ のボクセルの通し番号((x·g + y)·g + z)を返す。
    /// Python の common.unproject・voxel_index と同じ計算。</summary>
    int[] Voxelize(float[] depth, int size, Matrix4x4 camToWorld, int g)
    {
        var t = Mathf.Tan(demo.fov * 0.5f * Mathf.Deg2Rad);
        var vox = demo.span / g;
        var set = new HashSet<int>();
        for (var i = 0; i < size; i++)
        for (var j = 0; j < size; j++)
        {
            var d = depth[i * size + j];
            if (d <= 0f) continue;
            var cam = new Vector3(((j + 0.5f) / size * 2f - 1f) * t * d, ((i + 0.5f) / size * 2f - 1f) * t * d, -d);
            var p = camToWorld.MultiplyPoint3x4(cam);
            int x = Mathf.FloorToInt((p.x - demo.lo[0]) / vox), y = Mathf.FloorToInt((p.y - demo.lo[1]) / vox), z = Mathf.FloorToInt((p.z - demo.lo[2]) / vox);
            if (x < 0 || y < 0 || z < 0 || x >= g || y >= g || z >= g) continue;
            set.Add((x * g + y) * g + z);
        }
        var outv = new int[set.Count];
        set.CopyTo(outv);
        return outv;
    }

    /// <summary>今の視点(shotCam)の正解の深度を撮って左下に見せる。推定の深度のときは、RGB もページの深度の推定に通し、
    /// 推定の深度を見せて、推定の深度で表面としたボクセルを作る。</summary>
    IEnumerator ShotDepth()
    {
        hasPredDepth = false;
        Capture.Size = PredPx;
        if (!predDepth)
        {
            var (_, gtOnly) = Capture.Render(shotCam, Generator, false);
            PaintDepth(gtDepthTex, gtOnly);
            yield break;
        }
        while (NbvDepthStatus() == 1) yield return null;   // モデルの準備を待つ
        var (rgb, gt) = Capture.Render(shotCam, Generator, true);
        PaintDepth(gtDepthTex, gt);
        if (NbvDepthStatus() != 2)
        {
            depthFailed = true;
            predViewVoxels = new int[0];
            yield break;
        }
        var id = ++depthRequest;
        NbvDepthRequest(id, rgb, depthBuf, PredPx);
        while (depthDone != id && depthDone != -1 - id) yield return null;
        depthFailed = depthDone != id;
        predViewVoxels = depthFailed ? new int[0] : Voxelize(depthBuf, PredPx, shotCam.cameraToWorldMatrix, Grids[level]);
        if (!depthFailed)
        {
            PaintDepth(predDepthTex, depthBuf);
            hasPredDepth = true;
        }
    }

    /// <summary>深度(行は下から、物以外は 0)を色にする: 手前ほど明るい黄、奥ほど暗い青、物以外は黒。正解と推定で同じ色の範囲。</summary>
    static void PaintDepth(Texture2D tex, float[] depth)
    {
        var px = new Color32[depth.Length];
        for (var i = 0; i < depth.Length; i++)
        {
            if (depth[i] <= 0f) { px[i] = new Color32(0, 0, 0, 255); continue; }
            var t = Mathf.Clamp01((depth[i] - DepthNear) / (DepthFar - DepthNear));   // 0 = 手前、1 = 奥
            px[i] = Color32.Lerp(new Color32(255, 230, 90, 255), new Color32(30, 60, 160, 255), t);
        }
        tex.SetPixels32(px);   // Texture2D の行も下から順なので、そのまま入れる
        tex.Apply();
    }

    /// <summary>ページ(NbvDepth.jslib)から: 頼んだ番号 id の推定の深度を depthBuf に書き終えた(失敗したときは -1 - id)。</summary>
    public void OnDepth(string id) => depthDone = int.Parse(id);

    /// <summary>深度を選ぶ("pred" = 推定、"gt" = 正解)。今の物を最初からやり直す。</summary>
    public void SetDepthMode(string mode)
    {
        predDepth = mode != "gt";
        Restart();
    }

    /// <summary>ボクセルの大きさを選ぶ(0〜5。37.5・18.8・9.4・4.7・2.3・1.2 mm)。今の物を最初からやり直す。</summary>
    public void SetVoxelLevel(string i)
    {
        level = Mathf.Clamp(int.Parse(i), 0, Grids.Length - 1);
        Restart();
    }

    /// <summary>次の視点を撮るまで待つ: step ではボタン(か Space)が押されるまで、それ以外は StepSeconds 秒。</summary>
    IEnumerator WaitNextView()
    {
        stepRequested = false;
        if (PlayModes[playMode] == "step") yield return new WaitUntil(() => stepRequested || PlayModes[playMode] != "step");
        else yield return new WaitForSeconds(StepSeconds);
    }

    void AddMarker(Vector3 pos, float size, Color color)
    {
        var go = new GameObject("Marker", typeof(MeshFilter), typeof(MeshRenderer)) { layer = 31 };
        go.GetComponent<MeshFilter>().sharedMesh = sphere;
        var mr = go.GetComponent<MeshRenderer>();
        mr.material = new Material(MarkerMaterial);
        mr.material.SetColor("_BaseColor", color);
        mr.shadowCastingMode = ShadowCastingMode.Off;
        go.transform.position = pos;
        go.transform.localScale = Vector3.one * size;
        markers.Add(go);
    }

    void AddLine(Vector3 a, Vector3 b, Color color)
    {
        var go = new GameObject("Ray", typeof(MeshFilter), typeof(MeshRenderer)) { layer = 31 };
        go.GetComponent<MeshFilter>().sharedMesh = cube;
        var mr = go.GetComponent<MeshRenderer>();
        mr.material = new Material(MarkerMaterial);
        mr.material.SetColor("_BaseColor", color);
        mr.shadowCastingMode = ShadowCastingMode.Off;
        go.transform.position = (a + b) / 2;
        go.transform.rotation = Quaternion.LookRotation(b - a);
        go.transform.localScale = new Vector3(0.006f, 0.006f, (b - a).magnitude);
        markers.Add(go);
    }

    /// <summary>ページのボタンから: 選び方を変え、今の物の最初からやり直す。</summary>
    public void SetPolicy(string id)
    {
        method = id;
        Restart();
    }

    public void NextObject()
    {
        objIndex = (objIndex + 1) % demo.objects.Length;
        Restart();
    }

    public void PrevObject()
    {
        objIndex = (objIndex + demo.objects.Length - 1) % demo.objects.Length;
        Restart();
    }

    public void Replay() => Restart();

    public void SetPlayMode(string mode) => playMode = Mathf.Max(0, Array.IndexOf(PlayModes, mode));

    public void SetFreeCamera(string on)
    {
        freeCamera = on == "1";
        var e = ViewCam.transform.eulerAngles;
        yaw = e.y;
        pitch = e.x > 180f ? e.x - 360f : e.x;
    }

    void Restart()
    {
        if (loop != null) StopCoroutine(loop);
        loop = StartCoroutine(Loop());
    }

    void Update()
    {
        fps = Mathf.Lerp(fps, 1f / Mathf.Max(1e-4f, Time.unscaledDeltaTime), 0.05f);
        if (Input.GetKeyDown(KeyCode.N)) NextObject();
        if (Input.GetKeyDown(KeyCode.P)) PrevObject();
        if (Input.GetKeyDown(KeyCode.R)) Replay();
        if (Input.GetKeyDown(KeyCode.Space)) stepRequested = true;
        if (freeCamera)
        {
            MoveCamera();
            return;
        }
        // 物とボクセルの間を中心に 360 度回る。仰角 35 度で上から見下ろし、横から見たときに手前の物が奥を隠しにくくする
        angle += Time.deltaTime * OrbitDegPerSec;
        var center = new Vector3(VoxelOffsetX / 2, demo.target_y, 0);
        float az = angle * Mathf.Deg2Rad, el = 35f * Mathf.Deg2Rad;
        ViewCam.transform.position = center + 3.6f * new Vector3(Mathf.Cos(el) * Mathf.Sin(az), Mathf.Sin(el), Mathf.Cos(el) * Mathf.Cos(az));
        ViewCam.transform.LookAt(center);
    }

    /// <summary>free のカメラ: 左ドラッグで向き、WASD / 矢印で前後左右、Q/E で上下、Shift で 3 倍速(exp00010 と同じ)。</summary>
    void MoveCamera()
    {
        var cam = ViewCam.transform;
        if (Input.GetMouseButton(0) && GUIUtility.hotControl == 0)  // ボタンを押している間は回さない
        {
            yaw += Input.GetAxisRaw("Mouse X") * LookSpeed;
            pitch = Mathf.Clamp(pitch - Input.GetAxisRaw("Mouse Y") * LookSpeed, -85f, 85f);
        }
        cam.rotation = Quaternion.Euler(pitch, yaw, 0f);
        var move = Vector3.zero;
        if (Input.GetKey(KeyCode.W) || Input.GetKey(KeyCode.UpArrow)) move += cam.forward;
        if (Input.GetKey(KeyCode.S) || Input.GetKey(KeyCode.DownArrow)) move -= cam.forward;
        if (Input.GetKey(KeyCode.D) || Input.GetKey(KeyCode.RightArrow)) move += cam.right;
        if (Input.GetKey(KeyCode.A) || Input.GetKey(KeyCode.LeftArrow)) move -= cam.right;
        if (Input.GetKey(KeyCode.E)) move += Vector3.up;
        if (Input.GetKey(KeyCode.Q)) move -= Vector3.up;
        var fast = Input.GetKey(KeyCode.LeftShift) || Input.GetKey(KeyCode.RightShift);
        cam.position += move.normalized * MoveSpeed * (fast ? 3f : 1f) * Time.unscaledDeltaTime;
    }

    /// <summary>撮った k 枚目で新しく分かったボクセルの立方体を 1 つのメッシュにまとめて置く(撮った順の色)。
    /// 4.7 mm より細かいときは頂点を角の 8 個で共有した立方体、1.2 mm は点(画面の 1 画素)にして、頂点の数を抑える。</summary>
    void AddVoxels(int k)
    {
        var run = CurrentRun();
        int g = Grids[level];
        var vox = demo.span / g;
        int[] ids = run.steps[k].voxels;
        if (level > 0)   // 覆えた割合は正解の表面で数える(推定の深度のときも)
        {
            var fresh = new List<int>();
            foreach (var id in viewVoxels[run.views[k]]) if (fineSeen.Add(id)) fresh.Add(id);
            ids = fresh.ToArray();
            fineCoverage.Add((float)fineSeen.Count / Mathf.Max(1, fineTotal));
        }
        if (predDepth)   // 見せるのは推定の深度で表面としたボクセル
        {
            if (level == 0) pyPredSeen.UnionWith(run.steps[k].voxels);
            var fresh = new List<int>();
            foreach (var id in predViewVoxels) if (predSeen.Add(id)) fresh.Add(id);
            ids = fresh.ToArray();
        }
        if (g >= 1024) { AddPoints(ids, g, vox, k); return; }
        var shared = g >= 512;
        var lo = new Vector3(demo.lo[0] + VoxelOffsetX, demo.lo[1], demo.lo[2]);
        var verts = new List<Vector3>();
        var normals = new List<Vector3>();
        var tris = new List<int>();
        var cv = shared ? CornerVerts : cube.vertices;
        var cn = shared ? CornerVerts : cube.normals;
        var ct = shared ? CornerTris : cube.triangles;
        foreach (var idx in ids)
        {
            int x = idx / (g * g), y = idx / g % g, z = idx % g;
            var c = lo + new Vector3(x + 0.5f, y + 0.5f, z + 0.5f) * vox;
            var o = verts.Count;
            for (var i = 0; i < cv.Length; i++) { verts.Add(c + cv[i] * vox * 0.9f); normals.Add(shared ? cn[i].normalized : cn[i]); }
            foreach (var t in ct) tris.Add(o + t);
        }
        var mesh = new Mesh { indexFormat = IndexFormat.UInt32 };
        mesh.SetVertices(verts);
        mesh.SetNormals(normals);
        mesh.SetTriangles(tris, 0);
        mesh.RecalculateBounds();
        var go = new GameObject("Voxels", typeof(MeshFilter), typeof(MeshRenderer)) { layer = 31 };   // 撮る画像(推定の深度の入力)に写さない
        go.GetComponent<MeshFilter>().sharedMesh = mesh;
        var mr = go.GetComponent<MeshRenderer>();
        mr.sharedMaterial = stepMats[k];
        markers.Add(go);
        meshes.Add(mesh);
    }

    // 角の 8 個の頂点で作る立方体(1 辺 1、中心が原点。面は外向き)
    static readonly Vector3[] CornerVerts =
    {
        new Vector3(-.5f, -.5f, -.5f), new Vector3(.5f, -.5f, -.5f), new Vector3(.5f, .5f, -.5f), new Vector3(-.5f, .5f, -.5f),
        new Vector3(-.5f, -.5f, .5f), new Vector3(.5f, -.5f, .5f), new Vector3(.5f, .5f, .5f), new Vector3(-.5f, .5f, .5f),
    };
    static readonly int[] CornerTris =
    {
        0, 2, 1, 0, 3, 2,  4, 5, 6, 4, 6, 7,  0, 1, 5, 0, 5, 4,  3, 7, 6, 3, 6, 2,  0, 4, 7, 0, 7, 3,  1, 2, 6, 1, 6, 5,
    };

    /// <summary>1.2 mm のボクセルは、中心の点(1 画素)として描く。法線は撮った視点の向き(光の当たり方の目安)。</summary>
    void AddPoints(int[] ids, int g, float vox, int k)
    {
        var lo = new Vector3(demo.lo[0] + VoxelOffsetX, demo.lo[1], demo.lo[2]);
        var n = (ViewPosition(CurrentRun().views[k]) - new Vector3(0, demo.target_y, 0)).normalized;
        var verts = new Vector3[ids.Length];
        var normals = new Vector3[ids.Length];
        var index = new int[ids.Length];
        for (var i = 0; i < ids.Length; i++)
        {
            int idx = ids[i], x = idx / (g * g), y = idx / g % g, z = idx % g;
            verts[i] = lo + new Vector3(x + 0.5f, y + 0.5f, z + 0.5f) * vox;
            normals[i] = n;
            index[i] = i;
        }
        var mesh = new Mesh { indexFormat = IndexFormat.UInt32, vertices = verts, normals = normals };
        mesh.SetIndices(index, MeshTopology.Points, 0);
        var go = new GameObject("VoxelPoints", typeof(MeshFilter), typeof(MeshRenderer)) { layer = 31 };
        go.GetComponent<MeshFilter>().sharedMesh = mesh;
        go.GetComponent<MeshRenderer>().sharedMaterial = stepMats[k];
        markers.Add(go);
        meshes.Add(mesh);
    }

    void OnGUI()
    {
        if (demo == null) return;
        var run = CurrentRun();
        var style = new GUIStyle(GUI.skin.label) { fontSize = 15 };
        GUI.Label(new Rect(8, 4, 900, 22), $"{fps:F0} fps   object {objIndex + 1}/{demo.objects.Length} (seed {demo.objects[objIndex].seed})   method: {method}   " +
                                             $"depth: {(predDepth ? "estimated (INT8 ONNX in the browser)" : "true (ground truth)")}", style);
        if (run == null)
        {
            GUI.Label(new Rect(8, 24, 900, 22), "this method uses the true depth of all 64 views, so it is not defined with estimated depth (switch depth to true)", style);
            DrawControls(style);
            return;
        }
        var k = Mathf.Clamp(shown, 1, run.coverage.Length) - 1;
        var cov = level == 0 ? run.coverage[k] : fineCoverage.Count > 0 ? fineCoverage[Mathf.Min(k, fineCoverage.Count - 1)] : 0f;
        GUI.Label(new Rect(8, 24, 900, 22), $"views {shown}/{run.views.Length}   covered surface {100 * cov:F1}% (voxel {VoxelLabels[level]})   " +
                                              $"camera path {run.move_m:F1} m (all 6 views)", style);
        var st = NbvDepthStatus();
        if (predDepth && (st != 2 || depthFailed))
            GUI.Label(new Rect(8, 64, 900, 22), st == 1 ? "loading the depth model (INT8 ONNX, 29 MB) ..." : "the depth model is not available in this page (switch depth to true)", style);
        if (level > 0 && fineProgress < views.Length)
            GUI.Label(new Rect(8, 44, 900, 22), $"making {VoxelLabels[level]} voxels from the 64 candidate views ... {fineProgress}/{views.Length}", style);
        var size = Mathf.Min(Screen.height * 0.32f, 256f);
        GUI.DrawTexture(new Rect(8, Screen.height - size - 26, size, size), shotRT);
        GUI.Label(new Rect(8, Screen.height - 24, size, 22), "current view", style);
        // 右に今の視点の深度を半分の大きさで縦に 2 枚(上 = 正解、下 = 推定。手前 = 黄、奥 = 青、物以外 = 黒。同じ色の範囲)。
        // 名前は画像の左上(物以外の黒の上)に小さく書く
        var half = size * 0.5f;
        float dx = 12 + size, dy = Screen.height - size - 26;
        var small = new GUIStyle(style) { fontSize = 11 };
        GUI.DrawTexture(new Rect(dx, dy, half, half), gtDepthTex);
        GUI.Label(new Rect(dx + 3, dy + 1, half, 16), "true depth", small);
        if (predDepth)
        {
            if (hasPredDepth) GUI.DrawTexture(new Rect(dx, dy + half, half, half), predDepthTex);
            GUI.Label(new Rect(dx + 3, dy + half + 1, half, 16), "estimated depth", small);
        }
        // ボクセルの上に説明を出す(カメラが回るので画面の位置は毎フレーム求める)
        var p = ViewCam.WorldToScreenPoint(new Vector3(VoxelOffsetX, demo.target_y + 0.55f, 0));
        if (p.z > 0)
        {
            var center = new GUIStyle(style) { alignment = TextAnchor.MiddleCenter };
            GUI.Label(new Rect(p.x - 300, Screen.height - p.y - 11, 600, 22),
                      predDepth ? "surface voxels from the estimated depth (color = view order)" : "surface voxels found so far (color = view order)", center);
        }
        DrawControls(style);
    }

    static readonly string[] VoxelLabels = { "37.5", "18.8", "9.4", "4.7", "2.3", "1.2 mm" };

    /// <summary>右下の操作のボタン。</summary>
    void DrawControls(GUIStyle style)
    {
        float w = 330, x = Screen.width - w - 8, y = Screen.height - 210;
        GUI.Box(new Rect(x - 4, y - 4, w + 8, 206), GUIContent.none);
        GUI.Label(new Rect(x, y, 60, 24), "depth", style);
        var pd = GUI.Toolbar(new Rect(x + 60, y, w - 60, 24), predDepth ? 0 : 1, new[] { "estimated", "true" }) == 0;
        if (pd != predDepth) SetDepthMode(pd ? "pred" : "gt");
        y += 30;
        GUI.Label(new Rect(x, y, 60, 24), "voxel", style);
        var lv = GUI.Toolbar(new Rect(x + 60, y, w - 60, 24), level, VoxelLabels);
        if (lv != level) SetVoxelLevel(lv.ToString());
        y += 30;
        GUI.Label(new Rect(x, y, 60, 24), "play", style);
        playMode = GUI.Toolbar(new Rect(x + 60, y, w - 60, 24), playMode, new[] { "auto", "stay", "step" });
        GUI.Label(new Rect(x, y + 24, w, 20), new[] { "6 views, then the next object", "6 views, then stay on this object", "one view per click (or Space)" }[playMode]);
        y += 46;
        if (GUI.Button(new Rect(x, y, 80, 24), "< Prev (P)")) PrevObject();
        if (GUI.Button(new Rect(x + 84, y, 80, 24), "Replay (R)")) Replay();
        if (GUI.Button(new Rect(x + 168, y, 80, 24), "Next > (N)")) NextObject();
        GUI.enabled = PlayModes[playMode] == "step" && CurrentRun() != null && shown < CurrentRun().views.Length;
        if (GUI.Button(new Rect(x + 252, y, 78, 24), "Next view")) stepRequested = true;
        GUI.enabled = true;
        y += 30;
        GUI.Label(new Rect(x, y, 60, 24), "camera", style);
        var free = GUI.Toolbar(new Rect(x + 60, y, w - 60, 24), freeCamera ? 1 : 0, new[] { "orbit 360", "free move" }) == 1;
        if (free != freeCamera) SetFreeCamera(free ? "1" : "0");
        GUI.Label(new Rect(x, y + 26, w, 40), freeCamera ? "left drag: look  WASD: move\nQ/E: down/up  Shift: fast" : "turns around the object and the voxels");
    }
}
