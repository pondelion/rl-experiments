using System;
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// <summary>
/// 場面を開き、そのカメラの画像を 1 枚の JPEG にする(ページ・README のサムネイル用)。
/// 実行しないで、置いたままの場面を写す。バッチモードの -executeMethod で使う(-nographics は付けない。GPU で描く):
///   SceneThumbnail.Capture -scene Assets/.../X.unity -out 保存先.jpg [-width 1280 -height 720]
/// カメラは場面の Main Camera(なければ最初に見つかったカメラ)。
/// </summary>
public static class SceneThumbnail
{
    public static void Capture()
    {
        EditorSceneManager.OpenScene(GetArg("-scene"));
        var camera = Camera.main != null ? Camera.main : UnityEngine.Object.FindFirstObjectByType<Camera>();
        var w = int.Parse(OptionalArg("-width") ?? "1280");
        var h = int.Parse(OptionalArg("-height") ?? "720");
        var rt = new RenderTexture(w, h, 24);
        camera.targetTexture = rt;
        camera.Render();
        camera.targetTexture = null;
        RenderTexture.active = rt;
        var image = new Texture2D(w, h, TextureFormat.RGB24, false);
        image.ReadPixels(new Rect(0, 0, w, h), 0, 0);
        image.Apply();
        RenderTexture.active = null;
        var path = GetArg("-out");
        File.WriteAllBytes(path, image.EncodeToJPG(85));
        Debug.Log($"[SceneThumbnail] written {path}");
    }

    static string GetArg(string name) => OptionalArg(name) ?? throw new ArgumentException($"missing argument {name}");

    static string OptionalArg(string name)
    {
        var args = Environment.GetCommandLineArgs();
        var i = Array.IndexOf(args, name);
        return i < 0 || i + 1 >= args.Length ? null : args[i + 1];
    }
}
