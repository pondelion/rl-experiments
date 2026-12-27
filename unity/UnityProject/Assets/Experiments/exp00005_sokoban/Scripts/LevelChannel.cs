using System;
using System.Collections.Generic;
using Unity.MLAgents.SideChannels;

/// <summary>
/// Python と面(レベル)をやりとりするサイドチャンネル(観測・行動とは別の通信路)。
///
/// Python → Unity: 次に遊ぶ面の列。メッセージ = 面の数 n、続けて n 個の (面の番号 int, 面の文字列 100 文字)。
///   受け取った面は 1 本の待ち行列に積み、エピソードを始めた盤面から順に取り出す。
/// Unity → Python: 盤面がエピソードを始めるたびに (エージェントの番号 int, 面の番号 int) を送る。
///   Python はこれで、どのエージェントがどの面を遊んでいるかを知る(Prioritized Level Replay の点数づけに使う)。
///
/// 面の文字列は 10 x 10 のマスを行の順に並べたもの('#' 壁、' ' 床、'.' 目標、'$' 箱、'*' 目標の上の箱、'@' 人、'+' 目標の上の人)。
/// </summary>
public class LevelChannel : SideChannel
{
    /// <summary>Python の側(sokoban_env.py)と同じ値。</summary>
    public static readonly Guid Id = new Guid("8f5a3c2e-4b1d-4e6a-9c7f-2d3b5a6e8f10");

    readonly Queue<(int tag, string level)> queue = new Queue<(int, string)>();

    public LevelChannel()
    {
        ChannelId = Id;
    }

    /// <summary>待ち行列にある面の数。</summary>
    public int Pending => queue.Count;

    protected override void OnMessageReceived(IncomingMessage msg)
    {
        var n = msg.ReadInt32();
        for (var i = 0; i < n; i++)
        {
            var tag = msg.ReadInt32();
            var level = msg.ReadString();
            queue.Enqueue((tag, level));
        }
    }

    /// <summary>次の面を取り出す。待ち行列が空なら false。</summary>
    public bool TryDequeue(out (int tag, string level) item)
    {
        if (queue.Count > 0)
        {
            item = queue.Dequeue();
            return true;
        }
        item = default;
        return false;
    }

    /// <summary>エージェント agentId が面 tag でエピソードを始めたことを Python に知らせる。</summary>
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
