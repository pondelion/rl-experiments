using Unity.MLAgents;
using Unity.MLAgents.SideChannels;
using UnityEngine;

/// <summary>
/// 学習のとき(Python とつながっているとき)だけ働く。デモのときは何もしない。
///
/// - 盤面(SokobanAgent)を -boards の数(既定 64)まで複製する。1 つの Unity で多くの盤面を同時に動かし、
///   Python との 1 回の通信で全部の盤面の 1 手を進める(盤面ごとに Unity を起動するより、通信の回数が減って速い)。
/// - 面のやりとり(LevelChannel)を登録する。
/// - ML-Agents の自動のステップ(物理の時間ごと)を止め、1 フレームの中で何回も手動で進める。
///   倉庫番は物理を使わないので、時間の進み方に関係なく、Python が返すたびに次の手へ進んでよい。
/// </summary>
public class SokobanTraining : MonoBehaviour
{
    public SokobanAgent Template;

    /// <summary>1 フレームの中で進める手の数(多いほど描画などのフレームの手間の割合が減る)。</summary>
    public int StepsPerFrame = 1000;

    bool training;

    void Awake()
    {
        training = Academy.Instance.IsCommunicatorOn;
        if (!training) return;
        SokobanAgent.Channel = new LevelChannel();
        SideChannelManager.RegisterSideChannel(SokobanAgent.Channel);
        Academy.Instance.AutomaticSteppingEnabled = false;
        var boards = int.Parse(GetArg("-boards") ?? "64");
        for (var i = 1; i < boards; i++)
        {
            var clone = Instantiate(Template.gameObject, transform);
            clone.name = $"Board{i}";
        }
        Application.targetFrameRate = -1;
        QualitySettings.vSyncCount = 0;
    }

    void Update()
    {
        if (!training) return;
        for (var i = 0; i < StepsPerFrame; i++) Academy.Instance.EnvironmentStep();
    }

    static string GetArg(string name)
    {
        var args = System.Environment.GetCommandLineArgs();
        for (var i = 0; i < args.Length - 1; i++)
            if (args[i] == name) return args[i + 1];
        return null;
    }
}
