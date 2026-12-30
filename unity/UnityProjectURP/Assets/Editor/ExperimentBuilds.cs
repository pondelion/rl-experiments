using System;
using System.Linq;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEngine;

/// <summary>
/// 実験の場面を、学習用(Linux)・公開用(Web)にビルドする。バッチモードの -executeMethod で使う。
///
/// 引数:
///   -scene  ビルドする場面(例: Assets/Experiments/exp00001_hello_world/Scenes/HelloWorld.unity)
///   -output 出力先(Linux は実行ファイルのパス、Web はフォルダのパス)
///
/// 例:
///   Unity.exe -batchmode -nographics -quit -projectPath ... -executeMethod ExperimentBuilds.BuildLinux
///             -scene Assets/.../HelloWorld.unity -output \\wsl.localhost\...\HelloWorld.x86_64
/// </summary>
public static class ExperimentBuilds
{
    public static void BuildLinux() => Build(BuildTarget.StandaloneLinux64, BuildTargetGroup.Standalone);

    /// <summary>
    /// Windows 向け。カメラの画像を観測に使う場面の学習用(WSL の中の Linux のビルドでは GPU で画面を描けないため、
    /// Windows で動かして WSL の Python とつなぐ)。
    /// </summary>
    public static void BuildWindows() => Build(BuildTarget.StandaloneWindows64, BuildTargetGroup.Standalone);

    public static void BuildWeb()
    {
        // GitHub Pages・Hugging Face は Content-Encoding のヘッダを付けられないので、
        // 圧縮したファイルをブラウザの JS で展開する(Decompression Fallback)
        PlayerSettings.WebGL.compressionFormat = WebGLCompressionFormat.Gzip;
        PlayerSettings.WebGL.decompressionFallback = true;
        // Inference Engine の依存の com.unity.dt.app-ui のネイティブのコードが embind を使うが、
        // 既定のリンクには embind が入らず「undefined symbol: _embind_register_class」で失敗するため足す
        PlayerSettings.WebGL.emscriptenArgs = "-lembind";
        Build(BuildTarget.WebGL, BuildTargetGroup.WebGL);
    }

    static void Build(BuildTarget target, BuildTargetGroup group)
    {
        var scene = GetArg("-scene");
        var output = GetArg("-output");
        var options = new BuildPlayerOptions
        {
            scenes = new[] { scene },
            locationPathName = output,
            target = target,
            targetGroup = group,
            // -cleanBuild: 前回のビルドの途中結果を使わずに作り直す(途中結果を使ったビルドのプレイヤーが、起動の途中で止まったことがあったため)
            options = Environment.GetCommandLineArgs().Contains("-cleanBuild") ? BuildOptions.CleanBuildCache : BuildOptions.None,
        };
        var report = BuildPipeline.BuildPlayer(options);
        var summary = report.summary;
        Debug.Log($"[ExperimentBuilds] {target} {summary.result} size={summary.totalSize} " +
                  $"time={summary.totalTime} errors={summary.totalErrors} output={output}");
        // 失敗したら終了コードを 1 にして、呼び出し側で分かるようにする
        if (summary.result != BuildResult.Succeeded) EditorApplication.Exit(1);
    }

    static string GetArg(string name)
    {
        var args = Environment.GetCommandLineArgs();
        var i = Array.IndexOf(args, name);
        if (i < 0 || i + 1 >= args.Length) throw new ArgumentException($"missing argument {name}");
        return args[i + 1];
    }
}
