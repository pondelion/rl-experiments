using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

/// <summary>
/// 1 フレーム分の画像と正解データを書き出す(Unity Perception は使わない)。
///
/// 書き出すもの(index = 00000 など):
/// - rgb/index.png      : 通常の描画(URP のライティング・後処理込み)
/// - instance/index.png : 16 bit グレースケール。画素値 = 実の番号(0 = 背景・葉・茎など)
/// - depth/index.png    : 16 bit グレースケール。カメラからの奥行き [mm](0 = 空)
/// - labels/index.json  : 実ごとの bbox・面積・熟度・キーポイント 3 点、カメラ内部パラメータ
///
/// 番号画像の作り方: 全ての描画物を専用シェーダー(Hidden/GT/InstanceId)で float の描画先へ描き直す。
/// 実は自分の番号、それ以外は 0 を R に、奥行きを G に書く。ライティングも後処理も通らないので、値は正確に整数のまま読める。
/// キーポイントは 3D 座標をカメラで画像へ投影し、その画素の奥行きと比べて隠れているかを決める。
/// </summary>
public class GroundTruthCapture : MonoBehaviour
{
    public Material IdMaterial;
    public int Width = 1280;
    public int Height = 720;

    /// <summary>キーポイントが手前の物に隠れているとみなす奥行きの差 [m]。</summary>
    public float OcclusionTolerance = 0.01f;

    static readonly int GtId = Shader.PropertyToID("_GTId");
    public static readonly string[] KeypointNames = { "pedicel", "calyx", "blossom_end" };

    /// <summary>見えている実がこの数を超えるフレームは書き出さない(COCO の評価の 1 枚あたりの予測の上限 100 に合わせる)。</summary>
    public int MaxInstances = 100;

    /// <summary>
    /// 1 フレーム分の画像と正解(メモリの上)。画像の行は Unity のテクスチャの並び(下の行から順)。
    /// </summary>
    public class Frame
    {
        public byte[] Rgb;      // (Height, Width, 3) の RGB 8 bit
        public ushort[] Ids;    // (Height, Width) 実の番号(0 = 背景・葉・茎など)
        public ushort[] DepthMm;  // (Height, Width) カメラからの奥行き [mm](0 = 空)
        public string Json;     // ラベル(下の書式)
    }

    /// <summary>撮影してファイルに書き出す。見えている実が MaxInstances を超えたときは何も書かずに false を返す(呼び出し側がカメラを変えて撮り直す)。</summary>
    public bool Capture(Camera cam, GreenhouseGenerator gen, string outDir, int index)
    {
        var name = index.ToString("D5");
        var frame = Render(cam, gen, name + ".png");
        if (frame == null) return false;
        foreach (var sub in new[] { "rgb", "instance", "depth", "labels" })
            Directory.CreateDirectory(Path.Combine(outDir, sub));
        var rgb = new Texture2D(Width, Height, TextureFormat.RGB24, false, false);
        rgb.LoadRawTextureData(frame.Rgb);
        File.WriteAllBytes(Path.Combine(outDir, "rgb", name + ".png"), rgb.EncodeToPNG());
        DestroyImmediate(rgb);
        WriteR16(Path.Combine(outDir, "instance", name + ".png"), frame.Ids);
        WriteR16(Path.Combine(outDir, "depth", name + ".png"), frame.DepthMm);
        File.WriteAllText(Path.Combine(outDir, "labels", name + ".json"), frame.Json);
        return true;
    }

    /// <summary>
    /// 撮影して、画像と正解をメモリの上に作る。見えている実が MaxInstances を超えたときは null を返す。
    /// </summary>
    /// <param name="fileName">ラベルの file_name に書く名前。</param>
    public Frame Render(Camera cam, GreenhouseGenerator gen, string fileName)
    {
        var name = Path.GetFileNameWithoutExtension(fileName);

        // 1. 通常の描画。
        var rgbRT = RenderTexture.GetTemporary(Width, Height, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        var prevTarget = cam.targetTexture;
        cam.targetTexture = rgbRT;
        cam.aspect = (float)Width / Height;  // 投影行列を出力画像の縦横比に固定する(キーポイントの投影にも同じ行列を使う)
        var view = cam.worldToCameraMatrix;
        var proj = cam.projectionMatrix;
        var request = new UniversalRenderPipeline.SingleCameraRequest { destination = rgbRT };
        if (RenderPipeline.SupportsRenderRequest(cam, request)) RenderPipeline.SubmitRenderRequest(cam, request);
        else cam.Render();
        var rgb = ReadBack(rgbRT, TextureFormat.RGB24, false);

        // 2. 番号・奥行きの描画。
        var idRT = RenderTexture.GetTemporary(Width, Height, 24, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear);
        using (var cmd = new CommandBuffer { name = "GT InstanceId" })
        {
            cmd.SetRenderTarget(idRT);
            // 深度バッファが逆向き(手前 = 1、奥 = 0)の環境では、奥の値 0 で消して「大きい方が手前」で比べる。
            // シェーダーの ZTest LEqual のままだと(D3D12 で)奥の物が手前に上書きされた(check_gt.py の深度の分布で確認)。
            var reversed = SystemInfo.usesReversedZBuffer;
            IdMaterial.SetFloat("_GTZTest", (float)(reversed ? CompareFunction.GreaterEqual : CompareFunction.LessEqual));
            cmd.ClearRenderTarget(RTClearFlags.All, Color.clear, reversed ? 0f : 1f, 0);
            // renderIntoTexture=true にすると(D3D12 で)読み戻した画像が RGB と上下逆になった(check_gt.py で確認)ため false。
            cmd.SetViewProjectionMatrices(view, GL.GetGPUProjectionMatrix(proj, false));
            var fruitIds = new System.Collections.Generic.Dictionary<Renderer, int>();
            foreach (var f in gen.Fruits) fruitIds[f.Renderer] = f.Id;
            foreach (var r in gen.Renderers)
            {
                cmd.SetGlobalFloat(GtId, fruitIds.TryGetValue(r, out var id) ? id : 0);
                var subMeshes = r.GetComponent<MeshFilter>().sharedMesh.subMeshCount;
                for (var s = 0; s < subMeshes; s++) cmd.DrawRenderer(r, IdMaterial, s, 0);
            }
            Graphics.ExecuteCommandBuffer(cmd);
        }
        var idTex = ReadBack(idRT, TextureFormat.RGBAFloat, true);
        var px = idTex.GetPixels();  // 下の行から順(Unity のテクスチャの並び)
        DestroyImmediate(idTex);
        cam.targetTexture = prevTarget;
        RenderTexture.ReleaseTemporary(rgbRT);
        RenderTexture.ReleaseTemporary(idRT);

        // 3. 番号画像・奥行き画像(テクスチャと同じ並びのままにするので、向きは RGB と揃う)。
        var n = Width * Height;
        var ids = new ushort[n];
        var depthMm = new ushort[n];
        var count = new int[gen.Fruits.Count + 1];
        var minX = new int[count.Length]; var maxX = new int[count.Length];
        var minY = new int[count.Length]; var maxY = new int[count.Length];
        for (var i = 0; i < count.Length; i++) { minX[i] = minY[i] = int.MaxValue; maxX[i] = maxY[i] = -1; }
        for (var i = 0; i < n; i++)
        {
            var id = Mathf.RoundToInt(px[i].r);
            ids[i] = (ushort)id;
            depthMm[i] = (ushort)Mathf.Clamp(Mathf.RoundToInt(px[i].g * 1000f), 0, 65535);
            if (id <= 0 || id >= count.Length) continue;
            // 左上を原点とする画像座標(y は下向き)に直して bbox を取る。
            int x = i % Width, y = Height - 1 - i / Width;
            count[id]++;
            minX[id] = Mathf.Min(minX[id], x); maxX[id] = Mathf.Max(maxX[id], x);
            minY[id] = Mathf.Min(minY[id], y); maxY[id] = Mathf.Max(maxY[id], y);
        }
        var visibleCount = 0;
        for (var i = 1; i < count.Length; i++) if (count[i] > 0) visibleCount++;
        if (visibleCount > MaxInstances)
        {
            DestroyImmediate(rgb);
            return null;
        }
        var rgbBytes = rgb.GetRawTextureData();
        DestroyImmediate(rgb);

        // 4. ラベル(見えている画素が 1 つ以上ある実だけ)。
        var ci = CultureInfo.InvariantCulture;
        var sb = new StringBuilder();
        var fy = 0.5f * Height / Mathf.Tan(0.5f * cam.fieldOfView * Mathf.Deg2Rad);
        sb.Append("{\n");
        sb.AppendFormat(ci, "  \"file_name\": \"{0}.png\", \"width\": {1}, \"height\": {2},\n", name, Width, Height);
        sb.AppendFormat(ci, "  \"camera\": {{\"fx\": {0:F3}, \"fy\": {0:F3}, \"cx\": {1:F3}, \"cy\": {2:F3} }},\n", fy, 0.5f * Width, 0.5f * Height);
        // カメラの位置と向き(Unity のワールド座標。y が上、左手系)。
        var cp = cam.transform.position;
        var cr = cam.transform.rotation;
        sb.AppendFormat(ci, "  \"camera_pose\": {{\"position\": [{0:F4}, {1:F4}, {2:F4}], \"rotation_xyzw\": [{3:F5}, {4:F5}, {5:F5}, {6:F5}] }},\n",
            cp.x, cp.y, cp.z, cr.x, cr.y, cr.z, cr.w);
        sb.AppendFormat(ci, "  \"weather\": \"{0}\", \"ground\": \"{1}\",\n", gen.Weather, gen.GroundName);
        sb.Append("  \"annotations\": [");
        var first = true;
        foreach (var f in gen.Fruits)
        {
            if (count[f.Id] == 0) continue;
            sb.Append(first ? "\n" : ",\n");
            first = false;
            sb.AppendFormat(ci, "    {{\"id\": {0}, \"category\": \"tomato\", \"ripeness\": {1:F3}, \"area\": {2}, \"bbox\": [{3}, {4}, {5}, {6}], \"keypoints\": [",
                f.Id, f.Ripeness, count[f.Id], minX[f.Id], minY[f.Id], maxX[f.Id] - minX[f.Id] + 1, maxY[f.Id] - minY[f.Id] + 1);
            var kps = new[] { f.Pedicel, f.Calyx, f.Blossom };
            for (var k = 0; k < kps.Length; k++)
            {
                var (u, v, vis) = Keypoint(view, proj, kps[k], px);
                sb.AppendFormat(ci, "{0}{1:F2}, {2:F2}, {3}", k == 0 ? "" : ", ", u, v, vis);
            }
            sb.Append("]}");
        }
        sb.Append("\n  ]\n}\n");
        return new Frame { Rgb = rgbBytes, Ids = ids, DepthMm = depthMm, Json = sb.ToString() };
    }

    /// <summary>
    /// 3D の点を画像へ投影する。返す座標は左上原点・画素単位。
    /// 見え方: 0 = 画像の外かカメラの後ろ、1 = 画像内だが手前の物に隠れている、2 = 見えている。
    /// </summary>
    (float u, float v, int vis) Keypoint(Matrix4x4 view, Matrix4x4 proj, Vector3 world, Color[] px)
    {
        var pc = view.MultiplyPoint(world);  // カメラ座標(カメラは -z を向く)
        var depth = -pc.z;                    // カメラからの奥行き [m]
        var clip = proj * new Vector4(pc.x, pc.y, pc.z, 1f);
        if (depth <= 0f) return (0f, 0f, 0);
        var u = (clip.x / clip.w + 1f) * 0.5f * Width;
        var v = (1f - clip.y / clip.w) * 0.5f * Height;  // 上を 0 にする
        if (u < 0 || u >= Width || v < 0 || v >= Height) return (0f, 0f, 0);
        // px はテクスチャの並び(下の行から)なので行を反転して引く。
        int col = Mathf.Clamp((int)u, 0, Width - 1), row = Mathf.Clamp(Height - 1 - (int)v, 0, Height - 1);
        var hit = px[row * Width + col].g;
        var visible = hit <= 0f || hit >= depth - OcclusionTolerance;
        return (u, v, visible ? 2 : 1);
    }

    static Texture2D ReadBack(RenderTexture rt, TextureFormat format, bool linear)
    {
        var prev = RenderTexture.active;
        RenderTexture.active = rt;
        var tex = new Texture2D(rt.width, rt.height, format, false, linear);
        tex.ReadPixels(new Rect(0, 0, rt.width, rt.height), 0, 0);
        tex.Apply();
        RenderTexture.active = prev;
        return tex;
    }

    void WriteR16(string path, ushort[] data)
    {
        var tex = new Texture2D(Width, Height, TextureFormat.R16, false, true);
        tex.SetPixelData(data, 0);
        tex.Apply();
        File.WriteAllBytes(path, tex.EncodeToPNG());
        DestroyImmediate(tex);
    }
}
