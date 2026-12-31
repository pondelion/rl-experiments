using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using System.Reflection;
using UnityEngine;

/// <summary>
/// 腕の方策のエージェント(マグカップを掛ける)。0.1 秒ごとに判断する(物理 0.002 秒 × 50)。
///
/// 行動(連続値 7、Unity で ±1 に切る): 手先の目標の位置の移動量(3、1 回で最大 2 cm)・向きの回転量(3、ワールドの軸、1 回で最大 0.1 rad)・
///   グリッパの開き(1、-1 = 閉じる、+1 = 全開 8 cm)。手先の目標は、今の手先から 5 cm・30° より離れないように、机の上の範囲に切る
/// 観測(46、場の枠: 腕の根元が原点): 関節の角度(7)・速度(7)、指の開き(1)、手先の位置(3)・向き(回転の行列の 2 列、6)、
///   正解のキーポイント 5 つ(15)、直前の行動(7)
/// 報酬・終わり: MugTask.Evaluate。成功したら、残りの判断の数 × 1 回の報酬の最大を足して終える。机から落ちたら終える。最長 200 回(20 秒)
/// </summary>
public class ArmAgent : Agent
{
    public ArmController Arm;
    public MugTask Task;
    public const int ObsSize = 46, ActionSize = 7, MaxDecisions = 200;
    public const float MaxMove = 0.02f, MaxTurn = 0.1f, MaxLead = 0.05f, MaxLeadDeg = 30f;
    public static SeedChannel Channel;   // 学習のときだけ(ArmTraining が入れる)
    public static readonly float[] Ready = { 0f, -0.785f, 0f, -2.356f, 0f, 1.571f, 0.785f };

    Vector3 targetPos;      // 手先の目標(場の枠)
    Quaternion targetRot;
    readonly float[] prevAction = new float[ActionSize];
    System.Random rng;
    int agentId;
    public int Seed { get; private set; }
    public bool LastSuccess { get; private set; }

    public override void Initialize()
    {
        // Python の側のエージェントの番号(ML-Agents が最初に振る番号。exp00006 の CarAgent と同じ取り方)
        agentId = (int)typeof(Agent).GetField("m_EpisodeId", BindingFlags.NonPublic | BindingFlags.Instance).GetValue(this);
        rng = new System.Random(agentId + 12345);
        MaxStep = MaxDecisions;
    }

    public override void OnEpisodeBegin()
    {
        var mode = "random";
        if (Channel != null && Channel.TryDequeue(out var item)) { Seed = item.tag; mode = item.start; }
        else Seed = rng.Next(0, 1_000_000);
        Channel?.Report(agentId, Seed);
        // 腕の始めの姿勢: 用意の姿勢に ±0.1 rad の乱れ(評価 "fixed" では物の番号から決める)
        var r = mode == "fixed" ? new System.Random(Seed + 7919) : rng;
        var q = new float[7];
        for (var i = 0; i < 7; i++) q[i] = Ready[i] + ((float)r.NextDouble() * 2f - 1f) * 0.1f;
        Arm.Teleport(q, 0.08f);
        Task.Generate(Seed);
        // 関節の角度を置いた結果を各リンクの位置に反映する(物理を短く進める。他の場への影響は 0.0001 秒ぶん)
        if (Physics.simulationMode == SimulationMode.Script) Physics.Simulate(1e-4f);
        targetPos = Task.Local(Arm.Tcp.position);
        targetRot = Quaternion.Inverse(Task.transform.rotation) * Arm.Tcp.rotation;
        Arm.SetTcpTarget(Arm.Tcp.position, Arm.Tcp.rotation);
        System.Array.Clear(prevAction, 0, ActionSize);
        LastSuccess = false;
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        for (var i = 0; i < 7; i++) sensor.AddObservation(Arm.JointAngle(i));
        for (var i = 0; i < 7; i++) sensor.AddObservation(Arm.JointVelocity(i));
        sensor.AddObservation(Arm.FingerWidth);
        sensor.AddObservation(Task.Local(Arm.Tcp.position));
        var rot = Quaternion.Inverse(Task.transform.rotation) * Arm.Tcp.rotation;
        sensor.AddObservation(rot * Vector3.right);
        sensor.AddObservation(rot * Vector3.up);
        foreach (var k in Task.Keypoints()) sensor.AddObservation(Task.Local(k));
        sensor.AddObservation(prevAction);
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        var a = actions.ContinuousActions;
        for (var i = 0; i < ActionSize; i++) prevAction[i] = Mathf.Clamp(a[i], -1f, 1f);
        var tcp = Task.Local(Arm.Tcp.position);
        targetPos += new Vector3(prevAction[0], prevAction[1], prevAction[2]) * MaxMove;
        targetPos = tcp + Vector3.ClampMagnitude(targetPos - tcp, MaxLead);
        targetPos = new Vector3(Mathf.Clamp(targetPos.x, -0.5f, 0.5f), Mathf.Clamp(targetPos.y, 0.0f, 0.55f), Mathf.Clamp(targetPos.z, 0.15f, 0.8f));
        var w = new Vector3(prevAction[3], prevAction[4], prevAction[5]) * MaxTurn;
        if (w.sqrMagnitude > 1e-10f) targetRot = Quaternion.AngleAxis(w.magnitude * Mathf.Rad2Deg, w.normalized) * targetRot;
        var cur = Quaternion.Inverse(Task.transform.rotation) * Arm.Tcp.rotation;
        var lead = Quaternion.Angle(cur, targetRot);
        if (lead > MaxLeadDeg) targetRot = Quaternion.Slerp(cur, targetRot, MaxLeadDeg / lead);
        Arm.SetTcpTarget(Task.transform.TransformPoint(targetPos), Task.transform.rotation * targetRot);
        Arm.SetGripper((prevAction[6] + 1f) * 0.04f);
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var a = actionsOut.ContinuousActions;
        for (var i = 0; i < ActionSize; i++) a[i] = 0f;
        a[6] = 1f;
    }

    /// <summary>物理の 1 刻みの前(学習では ArmTraining が呼ぶ)。</summary>
    public void PhysicsTick(float dt)
    {
        Task.ClearContacts();
        Arm.Step(dt);
    }

    /// <summary>判断 1 回ぶんの物理のあと: 報酬と終わり。</summary>
    public void AfterDecision()
    {
        var (reward, success, failed) = Task.Evaluate(Arm.Tcp.position);
        AddReward(reward);
        if (success)
        {
            AddReward((MaxStep - StepCount) * MugTask.MaxStepReward);
            LastSuccess = true;
            EndEpisode();
        }
        else if (failed) EndEpisode();
    }
}
