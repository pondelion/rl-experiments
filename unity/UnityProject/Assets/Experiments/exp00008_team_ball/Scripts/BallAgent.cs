using System.Linq;
using System.Reflection;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

/// <summary>
/// ボール運びの 1 体(青・橙のチームに 2 体ずつ)。
///
/// 観測(方策に渡すもの):
///   - 光線のセンサー(子の RayFront・RayBack にある RayPerceptionSensorComponent3D)。当たった物の種類と距離。
///     種類はチームから見た向きで並べる(ボール・味方・相手・自分のゴール・相手のゴール・壁)ので、青と橙で同じ方策を使える
///   - この VectorSensor: 自分の向きで見た速度(前・横)と回転の速さ(3 個)
/// 行動(4 つの枝): 前後(0 なし・1 前・2 後ろ)、左右(0 なし・1 左・2 右)、向き(0 なし・1 左・2 右)、
///   蹴る(0 蹴らない、1〜13 正面から −30°〜+30° を 5° 刻みで選んだ向きに蹴る)。
/// 報酬・試合の終わりは BallArena が決める。
/// 動かす者が方策でないとき(手で書いた相手・ランダム・人)は、届いた行動を使わず、自分で決めた行動を使う。
/// </summary>
public class BallAgent : Agent
{
    public enum Controller { Policy = 0, Chaser = 1, Keeper = 2, Support = 3, Random = 4, Human = 5 }

    public const float MoveSpeed = 4f, BackSpeed = 2.5f, StrafeSpeed = 3f, TurnSpeed = 200f;
    public const float KickRange = 1.2f, KickAngle = 45f, KickSpeed = 7f, KickCooldown = 0.4f;
    /// <summary>蹴るの枝の 1〜13 が表す、正面から測った蹴る向き(度。−30〜+30 を 5° 刻み。負が左、正が右)。0 は蹴らない。</summary>
    public static readonly float[] KickAngles = Enumerable.Range(0, 13).Select(i => -30f + 5f * i).ToArray();
    public static readonly int[] Branches = { 3, 3, 3, KickAngles.Length + 1 };
    /// <summary>蹴るの枝で正面(0°)を表す番号。</summary>
    public const int KickStraight = 7;

    /// <summary>0 青(+x のゴールを攻める)、1 橙(−x のゴールを攻める)。</summary>
    public int Team;
    /// <summary>チームの中の番号(0・1)。</summary>
    public int Index;
    public BallArena Arena;
    public Controller Control = Controller.Policy;

    /// <summary>学習のとき BallTraining が true にし、物理の歩みを自分で進める。デモでは Unity の物理の時間で進める。</summary>
    public static bool ManualPhysics;

    /// <summary>Python がこのエージェントを指す番号(ML-Agents の agent_id)。</summary>
    public int AgentId { get; private set; } = -1;
    /// <summary>直前に使った行動(デモの表示用)。</summary>
    public int[] LastAction { get; } = new int[4];

    Rigidbody body;
    float kickTimer;
    int kickRequested;  // 0 蹴らない、1〜13 KickAngles の向き

    public override void Initialize()
    {
        AgentId = (int)typeof(Agent).GetField("m_EpisodeId", BindingFlags.NonPublic | BindingFlags.Instance).GetValue(this);
        body = GetComponent<Rigidbody>();
        MaxStep = 0;  // 打ち切りは BallArena が時間で行う
    }

    public override void OnEpisodeBegin()
    {
        // 4 体の配置は場がまとめて行う(青 0 が始めたときに場を並べ直す。他の 3 体は先に終えている)
        if (Team == 0 && Index == 0) Arena.StartMatch();
    }

    /// <summary>場が配置するときに呼ぶ。</summary>
    public void Place(Vector3 localPosition, float yawDeg)
    {
        transform.localPosition = localPosition;
        transform.localRotation = Quaternion.Euler(0f, yawDeg, 0f);
        body.position = transform.position;
        body.rotation = transform.rotation;
        body.linearVelocity = Vector3.zero;
        body.angularVelocity = Vector3.zero;
        kickTimer = 0f;
        kickRequested = 0;
        System.Array.Clear(LastAction, 0, 4);
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        var v = body.linearVelocity;
        sensor.AddObservation(Vector3.Dot(v, transform.forward) / MoveSpeed);
        sensor.AddObservation(Vector3.Dot(v, transform.right) / MoveSpeed);
        sensor.AddObservation(body.angularVelocity.y / (TurnSpeed * Mathf.Deg2Rad));
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        var a = actions.DiscreteActions;
        switch (Control)
        {
            case Controller.Policy:
                for (var i = 0; i < 4; i++) LastAction[i] = a[i];
                break;
            case Controller.Random:
                for (var i = 0; i < 4; i++) LastAction[i] = Random.Range(0, Branches[i]);
                break;
            case Controller.Human:
                HumanAction(LastAction);
                break;
            default:
                BallBots.Act(this, Control, LastAction);
                break;
        }
        kickRequested = LastAction[3];
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        // 方策のモデルがないとき(デモで手で書いた相手・人が動かす体)。OnActionReceived が動かす者に応じて置き換える
        var a = actionsOut.DiscreteActions;
        for (var i = 0; i < 4; i++) a[i] = 0;
    }

    /// <summary>キーボード: W/S 前後、A/D 左右、←/→ 向き、スペース 正面に蹴る、Q 左 30°・E 右 30° に蹴る。</summary>
    static void HumanAction(int[] action)
    {
        action[0] = Input.GetKey(KeyCode.W) || Input.GetKey(KeyCode.UpArrow) ? 1 : Input.GetKey(KeyCode.S) || Input.GetKey(KeyCode.DownArrow) ? 2 : 0;
        action[1] = Input.GetKey(KeyCode.A) ? 1 : Input.GetKey(KeyCode.D) ? 2 : 0;
        action[2] = Input.GetKey(KeyCode.LeftArrow) ? 1 : Input.GetKey(KeyCode.RightArrow) ? 2 : 0;
        action[3] = Input.GetKey(KeyCode.Q) ? 1 : Input.GetKey(KeyCode.Space) ? KickStraight : Input.GetKey(KeyCode.E) ? KickAngles.Length : 0;
    }

    /// <summary>物理の 1 歩の前に呼ぶ。行動から速度を決め、蹴る。</summary>
    public void PhysicsTick(float dt)
    {
        var forward = LastAction[0] == 1 ? MoveSpeed : LastAction[0] == 2 ? -BackSpeed : 0f;
        var side = LastAction[1] == 1 ? -StrafeSpeed : LastAction[1] == 2 ? StrafeSpeed : 0f;
        var turn = LastAction[2] == 1 ? -TurnSpeed : LastAction[2] == 2 ? TurnSpeed : 0f;
        body.linearVelocity = transform.forward * forward + transform.right * side;
        body.angularVelocity = new Vector3(0f, turn * Mathf.Deg2Rad, 0f);

        kickTimer -= dt;
        if (kickRequested > 0 && kickTimer <= 0f && BallInKickZone())
        {
            // 正面を選んだ角度だけ回した向きに飛ばす(押して運ぶのと違い、進む向きと別の向きへ出せる。壁際のボールも斜めに出せる)
            var dir = Quaternion.Euler(0f, KickAngles[kickRequested - 1], 0f) * transform.forward;
            dir.y = 0f;
            Arena.BallBody.linearVelocity = dir.normalized * KickSpeed;
            kickTimer = KickCooldown;
        }
        kickRequested = 0;  // 1 回の判断で蹴るのは 1 回まで
    }

    /// <summary>ボールが前方の蹴れる範囲(距離 KickRange 以内・正面から ±KickAngle)にあるか。</summary>
    public bool BallInKickZone()
    {
        var to = Arena.BallBody.position - body.position;
        to.y = 0f;
        return to.magnitude <= KickRange && Vector3.Angle(transform.forward, to) <= KickAngle;
    }

    void FixedUpdate()
    {
        if (!ManualPhysics) PhysicsTick(Time.fixedDeltaTime);
    }
}
