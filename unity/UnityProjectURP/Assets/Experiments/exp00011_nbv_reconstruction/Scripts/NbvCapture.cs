using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

/// <summary>
/// exp00011: 1 つの視点の RGB と、物だけの深度(正解)を描く。
///
/// 深度の描き方は exp00010 の GroundTruthCapture と同じ。全ての描画物を専用シェーダー(Hidden/GT/ObjectDepth)で float の描画先へ
/// 描き直し、R に番号(物 = 1、床 = 0)、G にカメラからの奥行き [m](カメラの向きに沿った距離)を書く。物の画素だけ奥行きを残し、
/// 床と空は 0 にする。ライティングも後処理も通らないので、値は正確に読める。
/// </summary>
public class NbvCapture : MonoBehaviour
{
    public Material DepthMaterial;
    public Renderer Floor;
    public int Size = 128;

    static readonly int GtId = Shader.PropertyToID("_GTId");

    /// <summary>
    /// cam の今の位置・向きで描く。rgb は (Size, Size, 3) の 8 bit(rgb が false なら null)、depth は (Size, Size) の奥行き [m]
    /// (物以外は 0)。どちらも行は下から順(Unity のテクスチャの並び)。
    /// </summary>
    public (byte[] rgb, float[] depth) Render(Camera cam, NbvObjectGenerator gen, bool withRgb)
    {
        cam.aspect = 1f;
        var view = cam.worldToCameraMatrix;
        var proj = cam.projectionMatrix;
        byte[] rgb = null;
        if (withRgb)
        {
            var rgbRT = RenderTexture.GetTemporary(Size, Size, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
            var prevTarget = cam.targetTexture;
            cam.targetTexture = rgbRT;
            var request = new UniversalRenderPipeline.SingleCameraRequest { destination = rgbRT };
            if (RenderPipeline.SupportsRenderRequest(cam, request)) RenderPipeline.SubmitRenderRequest(cam, request);
            else cam.Render();
            cam.targetTexture = prevTarget;
            var tex = ReadBack(rgbRT, TextureFormat.RGB24, false);
            rgb = tex.GetRawTextureData();
            DestroyImmediate(tex);
            RenderTexture.ReleaseTemporary(rgbRT);
        }

        var gtRT = RenderTexture.GetTemporary(Size, Size, 24, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear);
        using (var cmd = new CommandBuffer { name = "GT ObjectDepth" })
        {
            cmd.SetRenderTarget(gtRT);
            // 深度バッファが逆向き(手前 = 1)の環境では奥の値 0 で消して「大きい方が手前」で比べる(exp00010 と同じ)。
            var reversed = SystemInfo.usesReversedZBuffer;
            DepthMaterial.SetFloat("_GTZTest", (float)(reversed ? CompareFunction.GreaterEqual : CompareFunction.LessEqual));
            cmd.ClearRenderTarget(RTClearFlags.All, Color.clear, reversed ? 0f : 1f, 0);
            cmd.SetViewProjectionMatrices(view, GL.GetGPUProjectionMatrix(proj, false));
            // 床も描く(物の床に接する部分を隠す正しい前後関係のため)。番号 0 なので深度には残らない。
            cmd.SetGlobalFloat(GtId, 0f);
            cmd.DrawRenderer(Floor, DepthMaterial, 0, 0);
            cmd.SetGlobalFloat(GtId, 1f);
            foreach (var r in gen.Parts) cmd.DrawRenderer(r, DepthMaterial, 0, 0);
            Graphics.ExecuteCommandBuffer(cmd);
        }
        var gt = ReadBack(gtRT, TextureFormat.RGBAFloat, true);
        var px = gt.GetPixels();
        DestroyImmediate(gt);
        RenderTexture.ReleaseTemporary(gtRT);
        var depth = new float[Size * Size];
        for (var i = 0; i < depth.Length; i++) depth[i] = px[i].r > 0.5f ? px[i].g : 0f;
        return (rgb, depth);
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
}
