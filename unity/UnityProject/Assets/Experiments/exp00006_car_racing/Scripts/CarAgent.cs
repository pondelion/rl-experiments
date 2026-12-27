using System;
using System.Reflection;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

/// <summary>
/// 周回コース(RaceTrack)1 つを走る車 1 台と、それを運転するエージェント。
///
/// 車: 物理(Rigidbody)の箱。高さと傾きは固定し、水平面だけを動く。0.02 秒ごとの物理の 1 歩(PhysicsTick)で、
///   アクセル・ブレーキで前向きの速さを変え、ハンドルで向きを変え(曲がりの強さは横向きの加速度 12 m/s² までに抑える)、
///   横滑りの速さを毎歩一定の割合で減らす。壁は MeshCollider で、ぶつかったらエピソードを終える。
/// 行動(連続値 2 つ、0.1 秒ごと): ハンドル(-1 左 〜 1 右)、アクセル(正)・ブレーキと後退(負)(-1〜1)。
/// 観測:
///   - UseRays のとき: 車の前に扇形に出した 13 本の光線(左 90° 〜 右 90°、15° ごと)の、壁までの距離 ÷ 50 m(当たらなければ 1)
///   - UseRays でないとき: 光線は使わない(前方カメラの画像は CameraSensorComponent が別に渡す)
///   - どちらも: 前向きの速さ ÷ 30、横向きの速さ ÷ 10、向きの変わる速さ(rad/s)÷ 2、直前の行動 2 つ
///   位置・向き・コースの形・中心線は渡さない(中心線は報酬と 1 周の判定にだけ使う)。
/// 報酬: 中心線に沿って進んだ距離(m)× 0.1(戻ると負)。壁にぶつかると -10、1 周すると +10 で、どちらもエピソードを終える。
///   60 秒で打ち切り。
/// </summary>
public class CarAgent : Agent
{
    public const int Rays = 13;
    public const float RayRange = 50f, RayHeight = 0.5f;
    public const int VectorSizeWithRays = Rays + 5, VectorSizeWithoutRays = 5;
    public const float TimeLimit = 60f, ProgressReward = 0.1f, CrashPenalty = -10f, LapReward = 10f;
    public const float MaxSpeed = 30f, MaxReverse = 5f, EngineAccel = 12f, BrakeDecel = 20f, ReverseAccel = 4f;
    public const float MaxSteerDeg = 30f, Wheelbase = 2.5f, MaxLateralAccel = 12f, Grip = 8f;

    public RaceTrack Track;
    public bool UseRays = true;

    /// <summary>Python とのコースのやりとり(学習のときだけ。RaceTraining が作る)。</summary>
    public static TrackChannel Channel;

    /// <summary>待ち行列が空のとき(デモ・Unity の中での評価)の次のコースと始め方。</summary>
    public Func<(int seed, string start)> FallbackTrack;

    /// <summary>人の操作・ランダムな行動のときの行動(ハンドル, アクセル)。デモが設定する。</summary>
    public Func<Vector2> HeuristicAction;

    /// <summary>エピソードが終わったとき(次のコースを読む前)に呼ばれる。(1 周したか, ぶつかったか, 走った時間)。</summary>
    public event Action<bool, bool, float> EpisodeFinished;

    public float Steer { get; private set; }
    public float Throttle { get; private set; }
    public float Speed { get; private set; }
    public float Elapsed { get; private set; }
    public float Progress { get; private set; }
    public bool Crashed { get; private set; }
    public bool Lapped { get; private set; }
    public readonly float[] RayDistances = new float[Rays];

    Rigidbody body;
    int agentId = -1;
    int hint = -1;
    float lastS;
    bool started;
    bool hitWall;

    public override void Initialize()
    {
        if (Academy.Instance.IsCommunicatorOn)
            agentId = (int)typeof(Agent).GetField("m_EpisodeId", BindingFlags.NonPublic | BindingFlags.Instance).GetValue(this);
        body = GetComponent<Rigidbody>();
        MaxStep = 0;  // 打ち切りは時間(Elapsed)で行う
    }

    /// <summary>今のエピソードを成績に数えるか(デモでコースを選び直したときは数えない)。</summary>
    public bool CountEpisode { get; private set; } = true;

    /// <summary>今のエピソードを、成績に数えずに終える(デモのやり直し・コースの選び直し)。</summary>
    public void EndEpisodeWithoutCounting()
    {
        CountEpisode = false;
        EndEpisode();
    }

    public override void OnEpisodeBegin()
    {
        if (started) EpisodeFinished?.Invoke(Lapped, Crashed, Elapsed);
        started = true;
        CountEpisode = true;
        (int seed, string start) next;
        if (Channel == null || !Channel.TryDequeue(out next))
            next = FallbackTrack != null ? FallbackTrack() : (0, "start");
        Track.Build(next.seed);
        Channel?.Report(agentId, next.seed);

        var index = next.start == "random" ? UnityEngine.Random.Range(0, Track.Center.Count) : 0;
        var (position, rotation) = Track.Pose(index);
        transform.position = Track.transform.TransformPoint(position + Vector3.up * 0.5f);
        transform.rotation = Track.transform.rotation * rotation;
        body.position = transform.position;
        body.rotation = transform.rotation;
        body.linearVelocity = Vector3.zero;
        body.angularVelocity = Vector3.zero;
        hint = index;
        lastS = Track.Project(Track.transform.InverseTransformPoint(transform.position), ref hint);
        Steer = Throttle = Speed = 0f;
        Elapsed = Progress = 0f;
        Crashed = Lapped = hitWall = false;
        UpdateRays();
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        if (UseRays)
        {
            UpdateRays();
            foreach (var d in RayDistances) sensor.AddObservation(d / RayRange);
        }
        var v = body.linearVelocity;
        sensor.AddObservation(Vector3.Dot(v, transform.forward) / MaxSpeed);
        sensor.AddObservation(Vector3.Dot(v, transform.right) / 10f);
        sensor.AddObservation(body.angularVelocity.y / 2f);
        sensor.AddObservation(Steer);
        sensor.AddObservation(Throttle);
    }

    /// <summary>13 本の光線の、壁までの距離(m)を測る。デモの光線の表示にも使う。</summary>
    public void UpdateRays()
    {
        var origin = transform.position + Vector3.up * (RayHeight - transform.position.y + Track.transform.position.y);
        for (var i = 0; i < Rays; i++)
        {
            var angle = -90f + 15f * i;
            var dir = Quaternion.AngleAxis(angle, Vector3.up) * transform.forward;
            RayDistances[i] = Physics.Raycast(origin, dir, out var hit, RayRange, ~0, QueryTriggerInteraction.Ignore)
                ? hit.distance : RayRange;
        }
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        var a = actions.ContinuousActions;
        Steer = Mathf.Clamp(a[0], -1f, 1f);
        Throttle = Mathf.Clamp(a[1], -1f, 1f);
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var a = HeuristicAction != null ? HeuristicAction() : Vector2.zero;
        var c = actionsOut.ContinuousActions;
        c[0] = a.x;
        c[1] = a.y;
    }

    /// <summary>物理の 1 歩の前に呼ぶ。行動から車の速度を決める。</summary>
    public void PhysicsTick(float dt)
    {
        var forward = transform.forward;
        var right = transform.right;
        var v = body.linearVelocity;
        var speed = Vector3.Dot(v, forward);
        var lateral = Vector3.Dot(v, right);

        float accel;
        if (Throttle >= 0f) accel = Throttle * EngineAccel * (1f - Mathf.Clamp01(speed / MaxSpeed));
        else if (speed > 0.5f) accel = Throttle * BrakeDecel;
        else accel = Throttle * ReverseAccel * (1f - Mathf.Clamp01(-speed / MaxReverse));
        speed += accel * dt;

        // 自転車の模型の曲がり方(向きの変わる速さ = 速さ × tan(切れ角) / 軸距)。横向きの加速度の上限で抑える
        var yaw = speed * Mathf.Tan(Steer * MaxSteerDeg * Mathf.Deg2Rad) / Wheelbase;
        var maxYaw = MaxLateralAccel / Mathf.Max(Mathf.Abs(speed), 1f);
        yaw = Mathf.Clamp(yaw, -maxYaw, maxYaw);
        lateral *= Mathf.Exp(-Grip * dt);

        body.linearVelocity = forward * speed + right * lateral;
        body.angularVelocity = new Vector3(0f, yaw, 0f);
        Speed = speed;
    }

    /// <summary>物理の 1 歩の後に呼ぶ。進んだ距離の報酬・ぶつかったか・1 周したか・時間切れを調べる。</summary>
    public void AfterPhysics(float dt)
    {
        if (!started) return;
        Elapsed += dt;
        var s = Track.Project(Track.transform.InverseTransformPoint(transform.position), ref hint);
        var delta = s - lastS;
        if (delta > Track.Length * 0.5f) delta -= Track.Length;   // スタートの線を後ろへまたいだ
        if (delta < -Track.Length * 0.5f) delta += Track.Length;  // スタートの線を前へまたいだ
        lastS = s;
        Progress += delta;
        AddReward(delta * ProgressReward);

        if (hitWall)
        {
            Crashed = true;
            AddReward(CrashPenalty);
            EndEpisode();
        }
        else if (Progress >= Track.Length)
        {
            Lapped = true;
            AddReward(LapReward);
            EndEpisode();
        }
        else if (Elapsed >= TimeLimit)
        {
            EpisodeInterrupted();
        }
    }

    /// <summary>学習のとき RaceTraining が true にし、物理の歩みを自分で進める。デモでは Unity の物理の時間で進める。</summary>
    public static bool ManualPhysics;

    void FixedUpdate()
    {
        if (ManualPhysics) return;
        AfterPhysics(Time.fixedDeltaTime);  // 前の物理の 1 歩の結果
        PhysicsTick(Time.fixedDeltaTime);
    }

    void OnCollisionEnter(Collision collision)
    {
        hitWall = true;
    }

    void OnCollisionStay(Collision collision)
    {
        hitWall = true;
    }
}
