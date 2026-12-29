using Unity.MLAgents;
using Unity.MLAgents.SideChannels;
using UnityEngine;

/// <summary>
/// 学習のとき(Python とつながっているとき)だけ働く。デモのときは何もしない(exp00006 の RaceTraining と同じ形)。
///
/// - 場(Template)を -arenas の数(既定 16)まで複製し、Spacing m ずつ離して並べる(光線が隣の場に届かない距離)。
/// - 試合のやりとり(BallChannel)を登録する。
/// - ML-Agents の自動のステップと Unity の自動の物理を止め、「判断 1 回 → 物理 5 歩(0.02 秒 × 5 = 0.1 秒)」を
///   1 フレームの中で何回も手動で進める。デモと同じ 0.1 秒ごとの判断になる。
/// </summary>
public class BallTraining : MonoBehaviour
{
    public BallArena Template;
    public int StepsPerFrame = 200;
    public const int PhysicsStepsPerDecision = 5;
    public const float PhysicsDt = 0.02f, Spacing = 40f;

    bool training;
    BallArena[] arenas;
    BallAgent[] agents;

    void Awake()
    {
        training = Academy.Instance.IsCommunicatorOn;
        if (!training) return;
        BallArena.Channel = new BallChannel();
        SideChannelManager.RegisterSideChannel(BallArena.Channel);
        BallAgent.ManualPhysics = true;
        Academy.Instance.AutomaticSteppingEnabled = false;
        Physics.simulationMode = SimulationMode.Script;
        foreach (var agent in Template.Agents) agent.GetComponent<DecisionRequester>().DecisionPeriod = 1;

        var count = int.Parse(GetArg("-arenas") ?? "16");
        BallArena.ProgressReward = float.Parse(GetArg("-progressReward") ?? "0", System.Globalization.CultureInfo.InvariantCulture);
        var columns = Mathf.CeilToInt(Mathf.Sqrt(count));
        Template.ArenaIndex = 0;
        for (var i = 1; i < count; i++)
        {
            var clone = Instantiate(Template, transform);
            clone.name = $"Arena{i}";
            clone.ArenaIndex = i;
            clone.transform.position = Template.transform.position + new Vector3(i % columns, 0, i / columns) * Spacing;
        }
        arenas = FindObjectsByType<BallArena>(FindObjectsSortMode.None);
        agents = FindObjectsByType<BallAgent>(FindObjectsSortMode.None);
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
                foreach (var agent in agents) agent.PhysicsTick(PhysicsDt);
                Physics.Simulate(PhysicsDt);
                foreach (var arena in arenas) arena.AfterPhysics(PhysicsDt);
            }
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
