using Unity.MLAgents;
using Unity.MLAgents.SideChannels;
using UnityEngine;

/// <summary>
/// 学習のとき(Python とつながっているとき)だけ働く。デモのときは何もしない。
///
/// - コースと車の組(Template)を -tracks の数(既定 32)まで複製し、300 m ずつ離して並べる(光線が隣のコースに届かない距離)。
/// - コースのやりとり(TrackChannel)を登録する。
/// - ML-Agents の自動のステップと Unity の自動の物理を止め、1 フレームの中で「判断 1 回 → 物理 5 歩(0.02 秒 × 5 = 0.1 秒)」を
///   何回も手動で進める(画面の描画を待たずに、Python が返すたびに次へ進む)。デモと同じ 0.1 秒ごとの判断になる。
/// </summary>
public class RaceTraining : MonoBehaviour
{
    public GameObject Template;
    public int StepsPerFrame = 200;
    public const int PhysicsStepsPerDecision = 5;
    public const float PhysicsDt = 0.02f, Spacing = 300f;

    bool training;
    CarAgent[] cars;

    void Awake()
    {
        training = Academy.Instance.IsCommunicatorOn;
        if (!training) return;
        CarAgent.Channel = new TrackChannel();
        SideChannelManager.RegisterSideChannel(CarAgent.Channel);
        CarAgent.ManualPhysics = true;
        Academy.Instance.AutomaticSteppingEnabled = false;
        Physics.simulationMode = SimulationMode.Script;
        // -obs ray / camera: 学習する観測の車だけを残す(1 つの Unity で動かす方策は 1 つ)。判断は物理 5 歩ごとに 1 回を自分で数えるので、
        // ML-Agents の判断の間隔は 1(EnvironmentStep ごと)にする
        var useRays = (GetArg("-obs") ?? "ray") == "ray";
        foreach (var car in Template.GetComponentsInChildren<CarAgent>(true))
        {
            car.gameObject.SetActive(car.UseRays == useRays);
            car.GetComponent<DecisionRequester>().DecisionPeriod = 1;
        }
        var count = int.Parse(GetArg("-tracks") ?? "32");
        var columns = Mathf.CeilToInt(Mathf.Sqrt(count));
        for (var i = 1; i < count; i++)
        {
            var clone = Instantiate(Template, transform);
            clone.name = $"Lane{i}";
            clone.transform.position = Template.transform.position + new Vector3(i % columns, 0, i / columns) * Spacing;
        }
        cars = FindObjectsByType<CarAgent>(FindObjectsSortMode.None);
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
                foreach (var car in cars) car.PhysicsTick(PhysicsDt);
                Physics.Simulate(PhysicsDt);
                foreach (var car in cars) car.AfterPhysics(PhysicsDt);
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
