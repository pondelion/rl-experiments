using System;
using UnityEngine;

/// <summary>
/// 1 つの場(24 m × 16 m、四方に壁、四隅は斜めの壁で切る、短い辺の中央に幅 2.5 m のゴール)と、ボール・4 体のエージェント。
/// 四隅を斜めにするのは、ボールが隅に入って蹴り出せなくなるのを防ぐため。
///
/// - 試合の始め: 青 0 の OnEpisodeBegin から StartMatch が呼ばれ、次の試合(Python から届いたもの、なければ FallbackMatch)の
///   配置の乱数の種で 4 体とボールを置く。
/// - ゴール: ボールの中心がゴールの線を越えてゴールの中に入ったら、入れたチームの 2 体に +1、入れられたチームの 2 体に −1 で終わる。
/// - 時間切れ: TimeLimit 秒で打ち切り(引き分け。報酬なし)。
/// - ボールの前進の報酬(学習のときだけ、-progressReward で係数を渡す): 物理の 1 歩ごとに、ボールが青の攻める向き(+x)へ
///   動いた距離 ÷ 場の長さ(24 m) × 係数を青の 2 体に足し、同じ値を橙の 2 体から引く(両チームの合計は 0)。
///   ボールの位置の差なので、試合全体の和は「終わりの位置 − 始めの位置」だけで決まり、途中の往復では増えない。
/// 場の座標: 中心が原点、長い辺が x(青は +x のゴールを攻める)、短い辺が z。
/// </summary>
public class BallArena : MonoBehaviour
{
    public const float HalfLength = 12f, HalfWidth = 8f, GoalHalfWidth = 1.25f, GoalDepth = 1f, TimeLimit = 45f;
    /// <summary>四隅の斜めの壁が切り取る長さ(隅から各辺に沿って)。</summary>
    public const float CornerCut = 1.5f;
    public const float BallRadius = 0.25f, AgentRadius = 0.4f;

    /// <summary>青 0・青 1・橙 0・橙 1 の順。</summary>
    public BallAgent[] Agents;
    public Rigidbody BallBody;
    /// <summary>場の番号(Python とのやりとり用。BallTraining が付ける)。</summary>
    public int ArenaIndex;

    /// <summary>Python との試合のやりとり(学習のときだけ。BallTraining が作る)。</summary>
    public static BallChannel Channel;

    /// <summary>待ち行列が空のとき(デモ)の次の試合。</summary>
    public Func<BallMatch> FallbackMatch;

    /// <summary>試合が終わったとき(次の試合を並べる前)に呼ばれる。(青の得点 1 / 橙の得点 1 / 引き分け 0 を青から見た値, 試合の時間)。</summary>
    public event Action<int, float> MatchFinished;

    /// <summary>ボールの前進の報酬の係数(0 なら無し。BallTraining が -progressReward から設定する)。</summary>
    public static float ProgressReward;

    public BallMatch Current { get; private set; }
    public float Elapsed { get; private set; }
    bool playing;
    float lastBallX;

    /// <summary>攻める側が team のゴールの中心(場の座標)。team 0(青)は +x、1(橙)は −x のゴールを攻める。</summary>
    public static Vector3 GoalCenter(int team) => new Vector3(team == 0 ? HalfLength : -HalfLength, 0f, 0f);

    /// <summary>次の試合を受け取り、4 体とボールを置く(青 0 の OnEpisodeBegin から呼ばれる)。</summary>
    public void StartMatch()
    {
        BallMatch next;
        if (Channel == null || !Channel.TryDequeue(ArenaIndex, out next))
            next = FallbackMatch != null ? FallbackMatch() : new BallMatch { Seed = UnityEngine.Random.Range(0, int.MaxValue), Controllers = new int[4] };
        Current = next;
        for (var i = 0; i < 4; i++) Agents[i].Control = (BallAgent.Controller)next.Controllers[i];

        // 配置: 各チームが自陣の決まった 2 か所の近く(±1 m)、ボールは中央の線の近く(x は ±1 m、縦の z は ±4 m)。青と橙は場の中心について点対称
        var rng = new System.Random(next.Seed);
        float Jitter() => (float)(rng.NextDouble() * 2.0 - 1.0);
        Vector3[] spots = { new Vector3(-7.5f, 0f, 4f), new Vector3(-7.5f, 0f, -4f) };
        for (var i = 0; i < 4; i++)
        {
            var team = i / 2;
            var p = spots[i % 2] + new Vector3(Jitter(), 0f, Jitter());
            if (team == 1) p = -p;
            Agents[i].Place(p + Vector3.up * 0.5f, (team == 0 ? 90f : -90f) + Jitter() * 30f);
        }
        BallBody.transform.localPosition = new Vector3(Jitter(), BallRadius, Jitter() * 4f);
        BallBody.position = BallBody.transform.position;
        BallBody.linearVelocity = Vector3.zero;
        BallBody.angularVelocity = Vector3.zero;
        Elapsed = 0f;
        lastBallX = BallBody.transform.localPosition.x;
        playing = true;
        Channel?.ReportStart(ArenaIndex, next.MatchId, Array.ConvertAll(Agents, a => a.AgentId));
    }

    /// <summary>物理の 1 歩の後に呼ぶ。ゴール・時間切れを調べる。</summary>
    public void AfterPhysics(float dt)
    {
        if (!playing) return;
        Elapsed += dt;
        var b = transform.InverseTransformPoint(BallBody.position);
        if (ProgressReward != 0f)
        {
            var r = ProgressReward * (b.x - lastBallX) / (2f * HalfLength);
            for (var i = 0; i < 4; i++) Agents[i].AddReward(Agents[i].Team == 0 ? r : -r);
        }
        lastBallX = b.x;
        var inGoalMouth = Mathf.Abs(b.z) < GoalHalfWidth;
        if (inGoalMouth && b.x > HalfLength + BallRadius) Finish(1);
        else if (inGoalMouth && b.x < -HalfLength - BallRadius) Finish(-1);
        else if (Elapsed >= TimeLimit || Mathf.Abs(b.x) > HalfLength + GoalDepth + 1f || Mathf.Abs(b.z) > HalfWidth + 1f || b.y < -1f)
            Finish(0);  // 時間切れ(場の外へ出たときも。壁があるので起きないはず)
    }

    /// <summary>試合を終える。blueResult: 1 青が入れた、−1 橙が入れた、0 引き分け(打ち切り)。</summary>
    void Finish(int blueResult)
    {
        playing = false;
        MatchFinished?.Invoke(blueResult, Elapsed);
        // 青 0 を最後に終える(青 0 の OnEpisodeBegin が次の試合を並べるので、他の 3 体の終わりの観測を先に取る)
        for (var i = 3; i >= 0; i--)
        {
            var agent = Agents[i];
            if (blueResult == 0)
            {
                agent.EpisodeInterrupted();
                continue;
            }
            agent.AddReward(agent.Team == 0 ? blueResult : -blueResult);
            agent.EndEpisode();
        }
    }

    /// <summary>今の試合を数えずに終え、次の試合を始める(デモで方策や配置を選び直したとき)。</summary>
    public void Restart()
    {
        playing = false;
        for (var i = 3; i >= 0; i--) Agents[i].EpisodeInterrupted();
    }

    void FixedUpdate()
    {
        if (!BallAgent.ManualPhysics) AfterPhysics(Time.fixedDeltaTime);
    }
}
