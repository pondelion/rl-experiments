using Unity.MLAgents;
using Unity.MLAgents.SideChannels;
using UnityEngine;

/// <summary>
/// 学習のとき(Python とつながっているとき)だけ働く(exp00006 の RaceTraining と同じ作り)。
///
/// - 場(机・腕・物・エージェントの組、Template)を -areas の数(既定 16)まで複製し、3 m ずつ離して並べる
/// - 物の番号のやりとり(SeedChannel)を登録する
/// - ML-Agents の自動のステップと Unity の自動の物理を止め、1 フレームの中で「判断 1 回 → 物理 50 歩(0.002 秒 × 50 = 0.1 秒)→ 報酬」を
///   何回も手動で進める
/// </summary>
public class ArmTraining : MonoBehaviour
{
    public GameObject Template;
    public int StepsPerFrame = 20;
    public const int PhysicsStepsPerDecision = 50;
    public const float PhysicsDt = 0.002f, Spacing = 3f;

    bool training;
    ArmAgent[] agents;

    void Awake()
    {
        training = Academy.Instance.IsCommunicatorOn;
        if (!training) return;
        ArmAgent.Channel = new SeedChannel();
        SideChannelManager.RegisterSideChannel(ArmAgent.Channel);
        Academy.Instance.AutomaticSteppingEnabled = false;
        Physics.simulationMode = SimulationMode.Script;
        Template.GetComponentInChildren<DecisionRequester>().DecisionPeriod = 1;
        var count = int.Parse(GetArg("-areas") ?? "16");
        var columns = Mathf.CeilToInt(Mathf.Sqrt(count));
        for (var i = 1; i < count; i++)
        {
            var clone = Instantiate(Template, transform);
            clone.name = $"Area{i}";
            clone.transform.position = Template.transform.position + new Vector3(i % columns, 0, i / columns) * Spacing;
        }
        agents = FindObjectsByType<ArmAgent>(FindObjectsSortMode.None);
        foreach (var a in agents)
        {
            a.Arm.ManualStep = true;
            a.Arm.IgnoreSelfCollisions();
        }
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
                foreach (var a in agents) a.PhysicsTick(PhysicsDt);
                Physics.Simulate(PhysicsDt);
            }
            foreach (var a in agents) a.AfterDecision();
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
