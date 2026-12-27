using System;
using System.Collections.Generic;
using Unity.MLAgents.SideChannels;

/// <summary>
/// Python とコースをやりとりするサイドチャンネル(観測・行動とは別の通信路)。exp00005 の LevelChannel と同じ形。
///
/// Python → Unity: 次に走るコースの列。メッセージ = 数 n、続けて n 個の (コースの番号 int, 始め方の文字列)。
///   始め方は "random"(コースの上のランダムな位置から)か "start"(スタートの位置から。評価用)。
///   受け取ったコースは 1 本の待ち行列に積み、エピソードを始めた車から順に取り出す。
/// Unity → Python: 車がエピソードを始めるたびに (エージェントの番号 int, コースの番号 int) を送る。
/// </summary>
public class TrackChannel : SideChannel
{
    /// <summary>Python の側(race_env.py)と同じ値。</summary>
    public static readonly Guid Id = new Guid("3c9e7a41-6d2b-4f85-a1c3-7e5b9d2f4a60");

    readonly Queue<(int tag, string start)> queue = new Queue<(int, string)>();

    public TrackChannel()
    {
        ChannelId = Id;
    }

    /// <summary>待ち行列にあるコースの数。</summary>
    public int Pending => queue.Count;

    protected override void OnMessageReceived(IncomingMessage msg)
    {
        var n = msg.ReadInt32();
        for (var i = 0; i < n; i++)
        {
            var tag = msg.ReadInt32();
            var start = msg.ReadString();
            queue.Enqueue((tag, start));
        }
    }

    /// <summary>次のコースを取り出す。待ち行列が空なら false。</summary>
    public bool TryDequeue(out (int tag, string start) item)
    {
        if (queue.Count > 0)
        {
            item = queue.Dequeue();
            return true;
        }
        item = default;
        return false;
    }

    /// <summary>エージェント agentId がコース tag でエピソードを始めたことを Python に知らせる。</summary>
    public void Report(int agentId, int tag)
    {
        using (var msg = new OutgoingMessage())
        {
            msg.WriteInt32(agentId);
            msg.WriteInt32(tag);
            QueueMessageToSend(msg);
        }
    }
}
