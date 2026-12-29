using System;
using System.Collections.Generic;
using Unity.MLAgents.SideChannels;

/// <summary>
/// 1 試合の中身(Python が決めて Unity に送る)。
/// </summary>
public struct BallMatch
{
    /// <summary>試合の番号(Python が付ける。始まったことを知らせるときに返す)。</summary>
    public int MatchId;
    /// <summary>始まりの配置の乱数の種。</summary>
    public int Seed;
    /// <summary>4 体(青 0・青 1・橙 0・橙 1 の順)を誰が動かすか(BallAgent.Controller の番号)。</summary>
    public int[] Controllers;
}

/// <summary>
/// Python と試合をやりとりするサイドチャンネル(exp00007 の FetchChannel と同じ形)。
///
/// Python → Unity: 次の試合の列。メッセージ = 数 n、続けて n 個の
///   (場の番号, 試合の番号, 配置の乱数の種, 動かす者 × 4)(すべて int)。場ごとの待ち行列に積む。
/// Unity → Python: 場が試合を始めるたびに (場の番号, 試合の番号, 4 体のエージェントの番号) を送る。
/// </summary>
public class BallChannel : SideChannel
{
    /// <summary>Python の側(team_ball_env.py)と同じ値。</summary>
    public static readonly Guid Id = new Guid("3e6a9d4b-7c21-4f58-9b0e-5a1d2c8f6e47");

    readonly Dictionary<int, Queue<BallMatch>> queues = new Dictionary<int, Queue<BallMatch>>();

    public BallChannel()
    {
        ChannelId = Id;
    }

    protected override void OnMessageReceived(IncomingMessage msg)
    {
        var n = msg.ReadInt32();
        for (var i = 0; i < n; i++)
        {
            var arena = msg.ReadInt32();
            var match = new BallMatch { MatchId = msg.ReadInt32(), Seed = msg.ReadInt32(), Controllers = new int[4] };
            for (var k = 0; k < 4; k++) match.Controllers[k] = msg.ReadInt32();
            if (!queues.TryGetValue(arena, out var queue)) queues[arena] = queue = new Queue<BallMatch>();
            queue.Enqueue(match);
        }
    }

    /// <summary>場 arena の次の試合を取り出す。待ち行列が空なら false。</summary>
    public bool TryDequeue(int arena, out BallMatch match)
    {
        if (queues.TryGetValue(arena, out var queue) && queue.Count > 0)
        {
            match = queue.Dequeue();
            return true;
        }
        match = default;
        return false;
    }

    /// <summary>場 arena が試合 matchId を始めたことを、4 体のエージェントの番号と一緒に Python に知らせる。</summary>
    public void ReportStart(int arena, int matchId, IReadOnlyList<int> agentIds)
    {
        using var msg = new OutgoingMessage();
        msg.WriteInt32(arena);
        msg.WriteInt32(matchId);
        foreach (var id in agentIds) msg.WriteInt32(id);
        QueueMessageToSend(msg);
    }
}
