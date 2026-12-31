using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Net.Sockets;
using System.Text;
using UnityEngine;

/// <summary>
/// exp00011: 物の周りの複数の視点の画像・深度と、物の本当のメッシュを TCP で Python に送る。
///
/// 起動の引数に -streamPort があるときだけ動く(普通の再生では何もしない)。
///     NbvReconstruction.exe -batchmode -streamHost 127.0.0.1 -streamPort 5700
///
/// やりとり(数は little endian。Python が求め、Unity が返すのを繰り返す):
/// - Python → Unity: [長さ int32][JSON]。JSON は
///   {"seed": 物の seed, "views": [方位角 [度], 仰角 [度], 距離 [m], ...] を並べたもの, "size": 画像の幅 = 高さ,
///    "fov": 縦の画角 [度], "rgb": RGB も送るか, "mesh": 物のメッシュも送るか}
///   カメラは物の中心(原点の上 Target の高さ)を向く。位置 = 中心 + 距離 × (cos 仰角 sin 方位角, sin 仰角, cos 仰角 cos 方位角)。
/// - Unity → Python: [長さ int32][JSON {"n": 視点の数, "size": 幅, "fov": 画角, "cam_to_world": 視点ごとの 4×4 行列(行優先 16 個),
///   "mesh_v": 頂点の数, "mesh_t": 三角形の数}]
///   続けて視点ごとに [RGB (rgb のときだけ size × size × 3 バイト)][深度 (size × size の float32、物以外は 0)]、
///   最後に mesh のときだけ [頂点 (mesh_v × 3 の float32、ワールド座標)][三角形 (mesh_t × 3 の int32)]。
///   画像の行は下から順(Unity のテクスチャの並び)。cam_to_world は Unity の Camera.cameraToWorldMatrix
///   (カメラ座標は x 右・y 上・-z が前)。
/// </summary>
public class NbvStreamClient : MonoBehaviour
{
    public NbvObjectGenerator Generator;
    public NbvCapture Capture;
    public Camera Cam;

    /// <summary>カメラが向く物の中心の高さ [m]。</summary>
    public float Target = 0.35f;

    TcpClient client;
    BinaryReader reader;
    BinaryWriter writer;

    void Start()
    {
        var port = GetArg("-streamPort");
        if (port == null)
        {
            enabled = false;
            return;
        }
        QualitySettings.vSyncCount = 0;
        Application.targetFrameRate = -1;
        client = new TcpClient(GetArg("-streamHost") ?? "127.0.0.1", int.Parse(port)) { NoDelay = true };
        var stream = client.GetStream();
        reader = new BinaryReader(stream);
        writer = new BinaryWriter(stream);
        Debug.Log($"[NbvStreamClient] connected to port {port}");
        StartCoroutine(Loop());
    }

    /// <summary>カメラを物の周りの (方位角, 仰角, 距離) に置き、物の中心へ向ける。</summary>
    public static void PlaceCamera(Camera cam, float target, float azDeg, float elDeg, float dist)
    {
        float az = azDeg * Mathf.Deg2Rad, el = elDeg * Mathf.Deg2Rad;
        var center = new Vector3(0, target, 0);
        cam.transform.position = center + dist * new Vector3(Mathf.Cos(el) * Mathf.Sin(az), Mathf.Sin(el), Mathf.Cos(el) * Mathf.Cos(az));
        cam.transform.LookAt(center, Vector3.up);
    }

    IEnumerator Loop()
    {
        var ci = CultureInfo.InvariantCulture;
        while (true)
        {
            Request req;
            try
            {
                req = JsonUtility.FromJson<Request>(Encoding.UTF8.GetString(reader.ReadBytes(reader.ReadInt32())));
            }
            catch (Exception e) when (e is IOException || e is EndOfStreamException)
            {
                Debug.Log("[NbvStreamClient] connection closed");
                Application.Quit();
                yield break;
            }

            var changed = req.seed != Generator.CurrentSeed;
            Generator.Generate(req.seed);
            if (changed) yield return null;  // 照明(環境光)の更新を待つ(exp00010 で確認した、次のフレームに反映される挙動のため)
            Capture.Size = req.size;
            Cam.fieldOfView = req.fov;
            var n = req.views.Length / 3;
            var images = new List<(byte[] rgb, float[] depth)>();
            var mats = new StringBuilder();
            for (var k = 0; k < n; k++)
            {
                PlaceCamera(Cam, Target, req.views[3 * k], req.views[3 * k + 1], req.views[3 * k + 2]);
                images.Add(Capture.Render(Cam, Generator, req.rgb));
                var m = Cam.cameraToWorldMatrix;
                mats.Append(k == 0 ? "[" : ", [");
                for (var i = 0; i < 16; i++) mats.AppendFormat(ci, "{0}{1:R}", i == 0 ? "" : ", ", m[i / 4, i % 4]);
                mats.Append("]");
            }

            // 物のメッシュ(全ての部品をワールド座標にして 1 つにまとめる)。
            var verts = new List<Vector3>();
            var tris = new List<int>();
            if (req.mesh)
                foreach (var r in Generator.Parts)
                {
                    var mesh = r.GetComponent<MeshFilter>().sharedMesh;
                    var l2w = r.transform.localToWorldMatrix;
                    var offset = verts.Count;
                    foreach (var v in mesh.vertices) verts.Add(l2w.MultiplyPoint3x4(v));
                    foreach (var t in mesh.triangles) tris.Add(offset + t);
                }

            var json = string.Format(ci, "{{\"n\": {0}, \"size\": {1}, \"fov\": {2:R}, \"cam_to_world\": [{3}], \"mesh_v\": {4}, \"mesh_t\": {5}}}",
                n, req.size, req.fov, mats, verts.Count, tris.Count / 3);
            var jb = Encoding.UTF8.GetBytes(json);
            writer.Write(jb.Length);
            writer.Write(jb);
            foreach (var (rgb, depth) in images)
            {
                if (req.rgb) writer.Write(rgb);
                writer.Write(ToBytes(depth));
            }
            if (req.mesh)
            {
                var vf = new float[verts.Count * 3];
                for (var i = 0; i < verts.Count; i++) { vf[3 * i] = verts[i].x; vf[3 * i + 1] = verts[i].y; vf[3 * i + 2] = verts[i].z; }
                writer.Write(ToBytes(vf));
                var tb = new byte[tris.Count * 4];
                Buffer.BlockCopy(tris.ToArray(), 0, tb, 0, tb.Length);
                writer.Write(tb);
            }
            writer.Flush();
        }
    }

    void OnDestroy()
    {
        client?.Close();
    }

    static byte[] ToBytes(float[] a)
    {
        var b = new byte[a.Length * 4];
        Buffer.BlockCopy(a, 0, b, 0, b.Length);
        return b;
    }

    static string GetArg(string name)
    {
        var args = Environment.GetCommandLineArgs();
        for (var i = 0; i + 1 < args.Length; i++)
            if (args[i] == name) return args[i + 1];
        return null;
    }

    [Serializable]
    class Request
    {
        public int seed;
        public float[] views = new float[0];
        public int size = 128;
        public float fov = 40f;
        public bool rgb;
        public bool mesh;
    }
}
