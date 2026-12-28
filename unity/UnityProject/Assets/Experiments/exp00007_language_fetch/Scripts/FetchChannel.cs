using System;
using System.Collections.Generic;
using Unity.MLAgents.SideChannels;

/// <summary>
/// 1 エピソードの中身(Python が決めて Unity に送る)。
/// </summary>
public struct FetchEpisode
{
    /// <summary>配置の番号(物・台・台車の位置と、見た目の乱数の種)。</summary>
    public int Seed;
    /// <summary>目標の物の色(FetchRoom.ColorNames の番号)と形(FetchRoom.ShapeNames の番号)。</summary>
    public int TargetColor, TargetShape;
    /// <summary>目標の台の色(FetchRoom.ColorNames の番号)。</summary>
    public int PadColor;
    /// <summary>見た目: 0 既定、1 学習の見た目からランダム、2 学習で使っていない見た目からランダム。</summary>
    public int Look;
    /// <summary>カリキュラムの距離の上限(cm)。0 なら上限なし(本来の配置。val・test はいつも 0)。
    /// 0 より大きいとき、目標の物を目標の台の近く、台車を目標の物の近くに置く(重ならない最小の距離 + Reach 以内)。</summary>
    public int Reach;
    /// <summary>指示の文の単語の番号(FetchAgent.MaxTokens 個。足りない分は 0)。</summary>
    public int[] Tokens;
}

/// <summary>
/// Python とエピソードをやりとりするサイドチャンネル(exp00006 の TrackChannel と同じ形)。
///
/// Python → Unity: 次のエピソードの列。メッセージ = 数 n、続けて n 個の
///   (配置の番号, 目標の色, 目標の形, 目標の台の色, 見た目, 距離の上限 cm, 単語の番号 × MaxTokens)(すべて int)。
///   受け取ったエピソードは 1 本の待ち行列に積み、エピソードを始めた台車から順に取り出す。
/// Unity → Python: 台車がエピソードを始めるたびに (エージェントの番号, 配置の番号) を送る。
/// </summary>
public class FetchChannel : SideChannel
{
    /// <summary>Python の側(fetch_env.py)と同じ値。</summary>
    public static readonly Guid Id = new Guid("8b1f5c2e-4a7d-4e93-b6f0-2d9c3e7a5b14");

    readonly Queue<FetchEpisode> queue = new Queue<FetchEpisode>();

    public FetchChannel()
    {
        ChannelId = Id;
    }

    protected override void OnMessageReceived(IncomingMessage msg)
    {
        var n = msg.ReadInt32();
        for (var i = 0; i < n; i++)
        {
            var episode = new FetchEpisode
            {
                Seed = msg.ReadInt32(),
                TargetColor = msg.ReadInt32(),
                TargetShape = msg.ReadInt32(),
                PadColor = msg.ReadInt32(),
                Look = msg.ReadInt32(),
                Reach = msg.ReadInt32(),
                Tokens = new int[FetchAgent.MaxTokens],
            };
            for (var k = 0; k < FetchAgent.MaxTokens; k++) episode.Tokens[k] = msg.ReadInt32();
            queue.Enqueue(episode);
        }
    }

    /// <summary>次のエピソードを取り出す。待ち行列が空なら false。</summary>
    public bool TryDequeue(out FetchEpisode episode)
    {
        if (queue.Count > 0)
        {
            episode = queue.Dequeue();
            return true;
        }
        episode = default;
        return false;
    }

    /// <summary>エージェント agentId が配置 seed でエピソードを始めたことを Python に知らせる。
    /// details は後ろに足す値(前のエピソードの結果と、今の部屋の中身。FetchAgent.ReportDetails)。
    /// Python の古い側は最初の 2 つだけを読むので、足しても動く。</summary>
    /// <summary>
    /// 補助の損失の正解(FetchAgent.TargetBearing)を全台車まとめて送る。先頭を -1 にして Report と区別する:
    /// (-1, 台数, (台車の番号, 正解) × 台数)。次の判断の観測を集める直前に呼ぶ(観測と同じ時点の正解になる)。
    /// </summary>
    /// mates = true(-aux-labels 2)なら先頭を -2 にし、正解を 3 つずつ送る(目標、色だけ同じ物、形だけ同じ物)。
    public void ReportLabels(IReadOnlyList<FetchAgent> agents, bool mates = false)
    {
        using (var msg = new OutgoingMessage())
        {
            msg.WriteInt32(mates ? -2 : -1);
            msg.WriteInt32(agents.Count);
            foreach (var agent in agents)
            {
                msg.WriteInt32(agent.AgentId);
                msg.WriteInt32(agent.TargetBearing());
                if (!mates) continue;
                msg.WriteInt32(agent.MateBearing(true));
                msg.WriteInt32(agent.MateBearing(false));
            }
            QueueMessageToSend(msg);
        }
    }

    public void Report(int agentId, int seed, List<int> details = null)
    {
        using (var msg = new OutgoingMessage())
        {
            msg.WriteInt32(agentId);
            msg.WriteInt32(seed);
            if (details != null)
                foreach (var v in details) msg.WriteInt32(v);
            QueueMessageToSend(msg);
        }
    }
}
