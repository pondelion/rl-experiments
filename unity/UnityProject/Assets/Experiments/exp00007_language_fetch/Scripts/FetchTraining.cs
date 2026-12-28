using Unity.MLAgents;
using Unity.MLAgents.SideChannels;
using UnityEngine;

/// <summary>
/// 学習のとき(Python とつながっているとき)だけ働く。デモのときは何もしない(exp00006 の RaceTraining と同じ形)。
///
/// - 部屋と台車の組(Template)を -rooms の数(既定 32)まで複製し、30 m ずつ離して並べる(部屋の照明が隣に届かない距離)。
/// - エピソードのやりとり(FetchChannel)を登録する。
/// - ML-Agents の自動のステップと Unity の自動の物理を止め、1 フレームの中で「判断 1 回 → 物理 10 歩(0.02 秒 × 10 = 0.2 秒)」を
///   何回も手動で進める。デモと同じ 0.2 秒ごとの判断になる。
/// </summary>
public class FetchTraining : MonoBehaviour
{
    public GameObject Template;
    public int StepsPerFrame = 200;
    public const int PhysicsStepsPerDecision = 10;
    public const float PhysicsDt = 0.02f, Spacing = 30f;

    bool training, auxLabels, auxMates;  // 補助の損失の正解を判断ごとに送る(-aux-labels 1: 目標だけ、2: 目標と色・形だけ同じ物)
    FetchAgent[] agents;

    void Awake()
    {
        training = Academy.Instance.IsCommunicatorOn;
        if (!training) return;
        FetchAgent.Channel = new FetchChannel();
        SideChannelManager.RegisterSideChannel(FetchAgent.Channel);
        FetchAgent.ManualPhysics = true;
        auxLabels = GetArg("-aux-labels") == "1" || GetArg("-aux-labels") == "2";
        auxMates = GetArg("-aux-labels") == "2";
        FetchAgent.StillPenalty = float.Parse(GetArg("-still-penalty") ?? "0", System.Globalization.CultureInfo.InvariantCulture);
        Academy.Instance.AutomaticSteppingEnabled = false;
        Physics.simulationMode = SimulationMode.Script;
        foreach (var agent in Template.GetComponentsInChildren<FetchAgent>(true))
            agent.GetComponent<DecisionRequester>().DecisionPeriod = 1;  // 判断は物理 10 歩ごとに 1 回を自分で数える
        var count = int.Parse(GetArg("-rooms") ?? "32");
        var columns = Mathf.CeilToInt(Mathf.Sqrt(count));
        for (var i = 1; i < count; i++)
        {
            var clone = Instantiate(Template, transform);
            clone.name = $"Room{i}";
            clone.transform.position = Template.transform.position + new Vector3(i % columns, 0, i / columns) * Spacing;
        }
        agents = FindObjectsByType<FetchAgent>(FindObjectsSortMode.None);
        Application.targetFrameRate = -1;
        QualitySettings.vSyncCount = 0;
    }

    void Update()
    {
        if (!training) return;
        for (var i = 0; i < StepsPerFrame; i++)
        {
            Academy.Instance.EnvironmentStep();
            for (var k = 0; k < PhysicsStepsPerDecision; k++)
            {
                foreach (var agent in agents) agent.PhysicsTick();
                Physics.Simulate(PhysicsDt);
            }
            if (auxLabels) FetchAgent.Channel.ReportLabels(agents, auxMates);
        }
    }

    static string GetArg(string name)
    {
        var args = System.Environment.GetCommandLineArgs();
        for (var i = 0; i < args.Length - 1; i++)
            if (args[i] == name) return args[i + 1];
        return null;
    }
}
