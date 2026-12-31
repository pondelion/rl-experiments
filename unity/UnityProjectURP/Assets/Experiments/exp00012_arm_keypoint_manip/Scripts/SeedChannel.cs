using System;
using System.Collections.Generic;
using Unity.MLAgents.SideChannels;

/// <summary>
/// Python と物の番号をやりとりするサイドチャンネル(観測・行動とは別の通信路)。exp00006 の TrackChannel と同じ形。
///
/// Python → Unity: 次に使う物の列。メッセージ = 数 n、続けて n 個の (物の番号 int, 始め方の文字列)。
///   始め方は "random"(腕の始めの姿勢に乱れを足す。学習)か "fixed"(乱れも物の番号で決める。評価)。
///   受け取った物は 1 本の待ち行列に積み、エピソードを始めた腕から順に取り出す。
/// Unity → Python: 腕がエピソードを始めるたびに (エージェントの番号 int, 物の番号 int) を送る。
/// </summary>
public class SeedChannel : SideChannel
{
    /// <summary>Python の側(arm_env.py)と同じ値。</summary>
    public static readonly Guid Id = new Guid("7d4b2e19-3a6c-4f81-9b2d-5e8a1c7f3b40");

    readonly Queue<(int tag, string start)> queue = new Queue<(int, string)>();

    public SeedChannel()
    {
        ChannelId = Id;
    }

    /// <summary>待ち行列にある物の数。</summary>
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

    /// <summary>次の物を取り出す。待ち行列が空なら false。</summary>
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

    /// <summary>エージェント agentId が物 tag でエピソードを始めたことを Python に知らせる。</summary>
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
