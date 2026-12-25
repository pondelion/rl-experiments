using Unity.Burst;
using UnityEditor;

/// <summary>
/// エディタの中では Burst のコンパイルを切る。
///
/// Burst はエディタの中でその場で DLL を作って読み込むが、その DLL には署名がないため、
/// Windows のスマート アプリ コントロールが読み込みを止めて通知を出す。
/// 学習用(Linux)・公開用(Web)のビルドは Windows で動かさないので、この設定の影響を受けない。
/// </summary>
[InitializeOnLoad]
static class DisableBurstInEditor
{
    static DisableBurstInEditor()
    {
        BurstCompiler.Options.EnableBurstCompilation = false;
    }
}
