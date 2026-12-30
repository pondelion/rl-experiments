using System;
using System.Collections;
using System.IO;
using System.Net.Sockets;
using System.Text;
using UnityEngine;

/// <summary>
/// 画像と正解をファイルに保存せず、TCP で Python に直接送る(学習の側が受ける)。
///
/// 起動の引数に -streamPort があるときだけ動く(無ければ何もしないので、普通の再生にはそのまま使える)。
///     GreenhouseTomato.exe -batchmode -streamHost 127.0.0.1 -streamPort 5600
///
/// やりとり(数はすべて little endian の 32 bit 整数。Python が求め、Unity が 1 フレームを返すのを繰り返す):
/// - Python → Unity: [長さ][JSON]。JSON は {"seed": 場面の seed, "depth": 奥行きも送るか, "version": 場面の作り方の版,
///   "scene": 版 3 以上の場面の設定(SceneParams。省いた項目は版 3 の既定値)}
/// - Unity → Python: [長さ][ラベルの JSON][幅][高さ][RGB (高さ × 幅 × 3 バイト)][番号 (高さ × 幅 × 2 バイト)][奥行き (depth のときだけ、高さ × 幅 × 2 バイト)]
///   画像の行は下の行から順(Unity のテクスチャの並び)。上限を超える実が写るカメラしか見つからなかったときは、
///   ラベルの JSON を {"ok": false} にし、幅・高さを 0 にして画像を送らない。
/// </summary>
public class GreenhouseStreamClient : MonoBehaviour
{
    public GreenhouseGenerator Generator;
    public GroundTruthCapture Capture;

    /// <summary>上限を超えたときにカメラを変えて撮り直す回数の上限。</summary>
    public int MaxAttempts = 50;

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
        Debug.Log($"[GreenhouseStreamClient] connected to port {port}");
        StartCoroutine(Loop());
    }

    /// <summary>
    /// Python の求めごとに 1 フレームを返し続ける。天候(空・環境光)を変えた後は 1 フレーム待ってから描く
    /// (プレイヤーでは環境光の更新が次のフレームに反映され、すぐ描くと前のフレームの天候の環境光になった。
    /// 同じ seed を続けて 2 回描くと 1 回目だけ明るさが違ったことで確認した)。
    /// </summary>
    IEnumerator Loop()
    {
        while (true)
        {
            Request req;
            try
            {
                req = JsonUtility.FromJson<Request>(Encoding.UTF8.GetString(reader.ReadBytes(reader.ReadInt32())));
            }
            catch (Exception e) when (e is IOException || e is EndOfStreamException)
            {
                Debug.Log("[GreenhouseStreamClient] connection closed");
                Application.Quit();
                yield break;
            }

            Generator.SceneVersion = Mathf.Max(1, req.version);
            Generator.P = req.scene ?? new SceneParams();
            Generator.Generate(req.seed);
            GroundTruthCapture.Frame frame = null;
            for (var attempt = 0; frame == null && attempt < MaxAttempts; attempt++)
            {
                Generator.RandomizeView(req.seed, attempt);
                yield return null;  // 環境光の更新を待つ
                frame = Capture.Render(Generator.TargetCamera, Generator, $"{req.seed}.png");
            }
            var json = Encoding.UTF8.GetBytes(frame?.Json ?? "{\"ok\": false}");
            writer.Write(json.Length);
            writer.Write(json);
            writer.Write(frame == null ? 0 : Capture.Width);
            writer.Write(frame == null ? 0 : Capture.Height);
            if (frame != null)
            {
                writer.Write(frame.Rgb);
                writer.Write(ToBytes(frame.Ids));
                if (req.depth) writer.Write(ToBytes(frame.DepthMm));
            }
            writer.Flush();
        }
    }

    void OnDestroy()
    {
        client?.Close();
    }

    static byte[] ToBytes(ushort[] a)
    {
        var b = new byte[a.Length * 2];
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
        public bool depth;
        public int version;  // 場面の作り方の版(GreenhouseGenerator.SceneVersion。無いときは 1)
        public SceneParams scene = new SceneParams();  // 版 3 以上の場面の設定(無いときは版 3 の既定値)
    }
}
