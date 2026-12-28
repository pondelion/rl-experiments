using System;
using System.Collections.Generic;
using System.Reflection;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

/// <summary>
/// 部屋(FetchRoom)1 つの中の台車と、それを動かすエージェント。
///
/// 台車: 物理(Rigidbody)の箱。前進・後退(1.5 m/s)と、その場での回転(90°/s)だけ。壁と物にはぶつかって止まる。
/// 行動(離散 6 つから 1 つ、0.2 秒ごと): 0 何もしない、1 前進、2 後退、3 左に曲がる、4 右に曲がる、5 つかむ / 放す。
///   つかむ: 何も持っていないとき、前方(左右 40° 以内)1.2 m 以内のいちばん近い物を台車の上に載せる。
///   放す: 持っているとき、台車の 0.7 m 前に置く。そこが台の上でなくても、置いたらエピソードを終える。
/// 観測(画像は CameraSensorComponent が別に渡す):
///   - 物を持っているか(0 / 1)
///   - 指示: LanguageEmbedding が null なら単語の番号 MaxTokens 個(学習と、単語の埋め込みを学習した方策)、
///     そうでなければ文の埋め込み(事前学習済みの文の埋め込みの方策のデモ)
///   台車・物・台の位置、目標の向き、残りの時間は渡さない。
/// 報酬: 正しい物を正しい台に置くと 1 − 0.9 × 判断の回数 / 上限(BabyAI と同じ)。違う物・違う台・台の外に置くと 0。
///   どちらもエピソードを終える。正しい物を初めてつかんだとき +0.1(1 回だけ)。判断 150 回で打ち切り。
/// </summary>
public class FetchAgent : Agent
{
    public const int MaxTokens = 12, MaxDecisions = 150;
    public const float MoveSpeed = 1.5f, TurnDegPerSecond = 90f, GrabRange = 1.2f, GrabAngle = 40f, DropDistance = 0.7f;
    public const float GrabReward = 0.1f;

    public FetchRoom Room;

    /// <summary>Python とのエピソードのやりとり(学習のときだけ。FetchTraining が作る)。</summary>
    public static FetchChannel Channel;

    /// <summary>待ち行列が空のとき(デモ・Unity の中での評価)の次のエピソード。</summary>
    public Func<FetchEpisode> FallbackEpisode;

    /// <summary>人の操作・ランダムな行動のときの行動。デモが設定する。</summary>
    public Func<int> HeuristicAction;

    /// <summary>文の埋め込み(事前学習済みの文の埋め込みの方策のとき、デモが設定する)。null なら単語の番号を渡す。</summary>
    [NonSerialized] public float[] LanguageEmbedding;  // 保存しない(保存すると空の配列になり、null と区別できない)

    /// <summary>エピソードが終わったとき(次の配置を読む前)に呼ばれる。(成功したか, 判断の回数)。</summary>
    public event Action<bool, int> EpisodeFinished;

    public FetchEpisode Episode { get; private set; }
    public int Holding { get; private set; } = -1;
    public int Decisions { get; private set; }
    public bool Succeeded { get; private set; }
    /// <summary>最後に置いた物の番号(Room.Objects)と、置いた台の番号(台の外なら -1)。デモの表示用。</summary>
    public int LastPlacedObject { get; private set; } = -1;
    public int LastPlacedPad { get; private set; } = -1;
    /// <summary>最後に選んだ行動の番号(デモの表示用)。</summary>
    public int LastAction => action;
    /// <summary>最後に「つかむ / 置く」を選んだ時刻と、その結果(0 つかめなかった、1 つかんだ、2 置いた)。デモの表示用。</summary>
    public float LastGrabTime { get; private set; } = -10f;
    public int LastGrabResult { get; private set; }

    /// <summary>
    /// 動かないことへの罰(学習のとき FetchTraining が -still-penalty から設定する。既定 0 = 罰なし)。
    /// 判断ごとに、StillWindow 回前の判断のときの位置から StillDistance m 未満しか離れていなければ -StillPenalty。
    /// その場で回り続ける・その場で「つかむ」を押し続けるのを減らすため。
    /// </summary>
    public static float StillPenalty;
    public const int StillWindow = 10;
    public const float StillDistance = 0.5f;

    // 解析用の、今のエピソードの動き: 進んだ道のりの合計、出発点から最も離れた距離(どちらも m)、上の「動いていない」判断の数
    float travel, maxDisplacement;
    int stillCount;
    Vector3 startPosition, lastPosition;
    readonly Vector3[] recent = new Vector3[StillWindow];

    Rigidbody body;
    Camera frontCamera;
    int agentId = -1;
    int action;
    bool started, grabbedTarget;

    public override void Initialize()
    {
        if (Academy.Instance.IsCommunicatorOn)
            agentId = (int)typeof(Agent).GetField("m_EpisodeId", BindingFlags.NonPublic | BindingFlags.Instance).GetValue(this);
        body = GetComponent<Rigidbody>();
        frontCamera = GetComponent<CameraSensorComponent>()?.Camera;
        MaxStep = 0;  // 打ち切りは判断の回数で行う
    }

    /// <summary>今のエピソードを成績に数えるか(デモで配置を選び直したときは数えない)。</summary>
    public bool CountEpisode { get; private set; } = true;

    /// <summary>今のエピソードを、成績に数えずに終える(デモのやり直し・配置の選び直し)。</summary>
    public void EndEpisodeWithoutCounting()
    {
        CountEpisode = false;
        EndEpisode();
    }

    public override void OnEpisodeBegin()
    {
        if (started) EpisodeFinished?.Invoke(Succeeded, Decisions);
        started = true;
        CountEpisode = true;
        FetchEpisode next;
        if (Channel == null || !Channel.TryDequeue(out next))
            next = FallbackEpisode != null ? FallbackEpisode() : new FetchEpisode { Tokens = new int[MaxTokens] };
        Episode = next;
        // 前のエピソードの結果(置いた物の色・形、置いた台の色、終わったときに持っていた物の色・形。ないものは -1)。
        // 部屋を作り直す前に、物・台の番号を色・形に直しておく
        var details = new List<int>
        {
            started && LastPlacedObject >= 0 ? Room.ObjectColor[LastPlacedObject] : -1,
            started && LastPlacedObject >= 0 ? Room.ObjectShape[LastPlacedObject] : -1,
            started && LastPlacedObject >= 0 && LastPlacedPad >= 0 ? Room.PadColor[LastPlacedPad] : -1,
            started && Holding >= 0 ? Room.ObjectColor[Holding] : -1,
            started && Holding >= 0 ? Room.ObjectShape[Holding] : -1,
        };
        // 前のエピソードの動き(cm と回数。部屋の中身の後ろに付ける)
        var motion = new[] { Mathf.RoundToInt(travel * 100), Mathf.RoundToInt(maxDisplacement * 100), stillCount };
        LastPlacedObject = LastPlacedPad = -1;
        Holding = -1;
        var (position, rotation) = Room.Setup(next);

        transform.position = Room.transform.TransformPoint(position + Vector3.up * 0.2f);
        transform.rotation = Room.transform.rotation * rotation;
        body.position = transform.position;
        body.rotation = transform.rotation;
        body.linearVelocity = Vector3.zero;
        body.angularVelocity = Vector3.zero;

        // 今の部屋の中身: 物ごとに (色, 形, 最初の視界に入っているか)、台ごとに (色, 最初の視界に入っているか)、目標の物・台の番号
        for (var i = 0; i < Room.Objects.Length; i++)
            details.AddRange(new[] { Room.ObjectColor[i], Room.ObjectShape[i], InView(Room.Objects[i].position) ? 1 : 0 });
        for (var i = 0; i < Room.Pads.Length; i++)
            details.AddRange(new[] { Room.PadColor[i], InView(Room.Pads[i].transform.position) ? 1 : 0 });
        details.Add(Room.TargetObject);
        details.Add(Room.TargetPad);
        details.AddRange(motion);
        Channel?.Report(agentId, next.Seed, details);
        travel = maxDisplacement = 0f;
        stillCount = 0;
        startPosition = lastPosition = transform.position;
        Decisions = 0;
        action = 0;
        Succeeded = grabbedTarget = false;
    }

    /// <summary>点 world が台車のカメラの画角(縦横とも ±45°)に入っているか(手前の物に隠れるかは見ない)。</summary>
    bool InView(Vector3 world)
    {
        if (frontCamera == null) return false;
        var d = Quaternion.Inverse(frontCamera.transform.rotation) * (world - frontCamera.transform.position);
        return d.z > 0.05f && Mathf.Abs(d.x) <= d.z && Mathf.Abs(d.y) <= d.z;
    }

    /// <summary>Python とのやりとりで使う台車の番号(ML-Agents のエピソードの番号)。</summary>
    public int AgentId => agentId;

    /// <summary>
    /// 今向かうべきもの(持っていなければ目標の物、持っていれば目標の台)が、カメラの画像のどこにあるか。
    /// 0 視界の外、1 左 3 分の 1、2 中央、3 右 3 分の 1(手前の物に隠れるかは見ない)。
    /// </summary>
    public int TargetBearing() =>
        Bearing(Holding >= 0 ? Room.Pads[Room.TargetPad].transform.position : Room.Objects[Room.TargetObject].position);

    /// <summary>
    /// 目標の物と色だけが同じ物(sameColor = true)、または形だけが同じ物の、画像の中の位置(TargetBearing と同じ番号)。
    /// 部屋には色だけ・形だけが同じ目標でない物が 1 つずつある(FetchRoom)。色の語・形の語を別々に画像と結び付ける補助の損失の正解。
    /// </summary>
    public int MateBearing(bool sameColor)
    {
        var t = Room.TargetObject;
        for (var i = 0; i < Room.Objects.Length; i++)
        {
            if (i == t || i == Holding) continue;
            var color = Room.ObjectColor[i] == Room.ObjectColor[t];
            var shape = Room.ObjectShape[i] == Room.ObjectShape[t];
            if (sameColor ? color && !shape : shape && !color) return Bearing(Room.Objects[i].position);
        }
        return 0;
    }

    int Bearing(Vector3 world)
    {
        if (frontCamera == null || !InView(world)) return 0;
        var d = Quaternion.Inverse(frontCamera.transform.rotation) * (world - frontCamera.transform.position);
        var x = d.x / d.z;  // -1(左の端)〜 1(右の端)
        return x < -1f / 3f ? 1 : x > 1f / 3f ? 3 : 2;
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        sensor.AddObservation(Holding >= 0 ? 1f : 0f);
        if (LanguageEmbedding != null)
        {
            foreach (var v in LanguageEmbedding) sensor.AddObservation(v);
        }
        else
        {
            for (var k = 0; k < MaxTokens; k++) sensor.AddObservation(Episode.Tokens != null ? Episode.Tokens[k] : 0);
        }
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        action = actions.DiscreteActions[0];
        TrackMotion();
        Decisions++;
        if (action == 5)
        {
            LastGrabTime = Time.time;
            if (Holding < 0)
            {
                Grab();
                LastGrabResult = Holding >= 0 ? 1 : 0;
            }
            else
            {
                LastGrabResult = 2;
                Release();
                return;
            }
        }
        if (Decisions >= MaxDecisions) EpisodeInterrupted();
    }

    /// <summary>判断ごとの位置から、動きの記録と、動かないことへの罰をつける(判断の回数を数える前に呼ぶ)。</summary>
    void TrackMotion()
    {
        var p = transform.position;
        p.y = 0f;
        var last = lastPosition;
        last.y = 0f;
        var start = startPosition;
        start.y = 0f;
        travel += Vector3.Distance(p, last);
        maxDisplacement = Mathf.Max(maxDisplacement, Vector3.Distance(p, start));
        lastPosition = p;
        var slot = Decisions % StillWindow;  // StillWindow 回前の判断のときの位置が入っている
        if (Decisions >= StillWindow && Vector3.Distance(p, recent[slot]) < StillDistance)
        {
            stillCount++;
            if (StillPenalty > 0f) AddReward(-StillPenalty);
        }
        recent[slot] = p;
    }

    void Grab()
    {
        var best = -1;
        var bestDistance = GrabRange;
        for (var i = 0; i < Room.Objects.Length; i++)
        {
            var d = Room.Objects[i].position - transform.position;
            d.y = 0f;
            if (d.magnitude <= bestDistance && Vector3.Angle(transform.forward, d) <= GrabAngle)
            {
                best = i;
                bestDistance = d.magnitude;
            }
        }
        if (best < 0) return;
        Holding = best;
        var obj = Room.Objects[best];
        obj.GetComponent<Collider>().enabled = false;
        obj.SetParent(transform, true);
        obj.localPosition = new Vector3(0f, 0.35f + obj.localScale.y * 0.5f, 0f);
        if (best == Room.TargetObject && !grabbedTarget)
        {
            grabbedTarget = true;
            AddReward(GrabReward);
        }
    }

    void Release()
    {
        var obj = Room.Objects[Holding];
        var drop = Room.transform.InverseTransformPoint(transform.position + transform.forward * DropDistance);
        obj.SetParent(Room.transform, false);
        obj.localPosition = new Vector3(drop.x, obj.localPosition.y, drop.z);
        var pad = Room.PadAt(drop);
        LastPlacedObject = Holding;
        LastPlacedPad = pad;
        Succeeded = Holding == Room.TargetObject && pad == Room.TargetPad;
        if (Succeeded) AddReward(1f - 0.9f * Decisions / MaxDecisions);
        Holding = -1;
        EndEpisode();
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var discrete = actionsOut.DiscreteActions;
        discrete[0] = HeuristicAction != null ? HeuristicAction() : 0;
    }

    /// <summary>物理の 1 歩の前に呼ぶ。行動から台車の速度を決める。</summary>
    public void PhysicsTick()
    {
        var speed = action == 1 ? MoveSpeed : action == 2 ? -MoveSpeed : 0f;
        var turn = action == 3 ? -TurnDegPerSecond : action == 4 ? TurnDegPerSecond : 0f;
        body.linearVelocity = transform.forward * speed;
        body.angularVelocity = new Vector3(0f, turn * Mathf.Deg2Rad, 0f);
    }

    /// <summary>学習のとき FetchTraining が true にし、物理の歩みを自分で進める。デモでは Unity の物理の時間で進める。</summary>
    public static bool ManualPhysics;

    void FixedUpdate()
    {
        if (ManualPhysics) return;
        PhysicsTick();
    }
}
