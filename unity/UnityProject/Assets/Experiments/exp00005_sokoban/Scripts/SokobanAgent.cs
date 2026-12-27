using System;
using System.Reflection;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

/// <summary>
/// 倉庫番の盤面 1 つと、それを解くエージェント。規則は普通の倉庫番と同じで、マス目の上を 1 マスずつ動く。
///
/// 盤面: 10 x 10 のマス(外周は壁)。箱を全部、目標のマスに押して乗せると解けたことになる。箱は押せるだけで引けない。
/// 行動(1 回の判断につき 1 つ): 0 何もしない、1 上、2 下、3 左、4 右。進む先が箱で、その先が床か目標なら箱を 1 マス押す。
///   進めない向き(壁、2 つ続いた箱、箱の先が壁)を選んだときは動かない。
/// 観測(数値 100 個): 盤面の各マスの中身の番号(下の Wall〜PlayerOnTarget)を行の順に並べたもの。
///   倉庫番を遊ぶ人と同じく、盤面全体が見える。これ以外(手数の残り、解き方、箱と目標の対応など)は渡さない。
///   Python の側で、番号を「壁・目標・箱・人」の 4 枚の 0/1 の面に直してから方策に入れる。
/// 報酬(gym-sokoban・Boxoban の標準と同じ): 1 手ごとに -0.1、箱を目標に乗せると +1、目標から外すと -1、
///   全部乗せると +10 でエピソードを終える。120 手で打ち切り。
///
/// 面は、Python から LevelChannel で送られた待ち行列から取り出す(学習・Python での評価)。
/// 待ち行列が空のとき(デモ・Unity の中だけでの評価)は FallbackLevel で決める。
/// </summary>
public class SokobanAgent : Agent
{
    public const int Size = 10, Cells = Size * Size, MaxMoves = 120;

    // マスの中身の番号(観測に入れる値)
    public const int Wall = 0, Floor = 1, Target = 2, Box = 3, BoxOnTarget = 4, Player = 5, PlayerOnTarget = 6;

    // 行動ごとの行・列の動き(0 何もしない、1 上、2 下、3 左、4 右)
    static readonly int[] RowStep = { 0, -1, 1, 0, 0 }, ColStep = { 0, 0, 0, -1, 1 };

    public const float StepPenalty = -0.1f, BoxOnTargetReward = 1f, BoxOffTargetPenalty = -1f, SolvedReward = 10f;

    /// <summary>Python との面のやりとり(学習のときだけ。SokobanTraining が作る)。</summary>
    public static LevelChannel Channel;

    /// <summary>待ち行列が空のときに次の面を決める(デモが設定する)。(面の番号, 面の文字列) を返す。</summary>
    public Func<(int tag, string level)> FallbackLevel;

    /// <summary>人の操作・ランダムな行動のときの次の行動(デモが設定する)。</summary>
    public Func<int> HeuristicAction;

    public readonly bool[] Walls = new bool[Cells], Targets = new bool[Cells], Boxes = new bool[Cells];
    public int PlayerCell { get; private set; }
    public int LevelTag { get; private set; } = -1;
    public int BoxCount { get; private set; }
    public int BoxesOnTarget { get; private set; }
    public int Moves { get; private set; }
    public bool Solved { get; private set; }

    /// <summary>直前の手で押した箱の動き(押していなければ -1)。デモの動きの表示に使う。</summary>
    public int LastPushFrom { get; private set; } = -1;
    public int LastPushTo { get; private set; } = -1;

    /// <summary>面を読み込んだとき(エピソードの始め)に呼ばれる。デモの表示の作り直しに使う。</summary>
    public event Action LevelLoaded;

    /// <summary>
    /// エピソードが終わったとき(解けた・120 手で打ち切り・途中で終えた)、次の面を読む前に呼ばれる。引数は (解けたか, 手数)。
    /// デモの成績の数え方と、Unity の中だけでの評価に使う。
    /// </summary>
    public event Action<bool, int> EpisodeFinished;

    int agentId = -1;
    bool hasLevel;

    public override void Initialize()
    {
        // Python に送るエージェントの番号。ML-Agents はこの値を agent_id として Python に渡す(エージェントごとに一定)。
        // 外から読む手段がないので、学習のときだけリフレクションで読む
        if (Academy.Instance.IsCommunicatorOn)
            agentId = (int)typeof(Agent).GetField("m_EpisodeId", BindingFlags.NonPublic | BindingFlags.Instance).GetValue(this);
        MaxStep = MaxMoves;
    }

    public override void OnEpisodeBegin()
    {
        if (hasLevel) EpisodeFinished?.Invoke(Solved, Moves);
        hasLevel = true;
        (int tag, string level) next;
        if (Channel == null || !Channel.TryDequeue(out next))
        {
            if (FallbackLevel == null)
                throw new InvalidOperationException("no level: the level queue from Python is empty and no fallback is set");
            next = FallbackLevel();
        }
        Load(next.level);
        LevelTag = next.tag;
        Channel?.Report(agentId, next.tag);
        LevelLoaded?.Invoke();
    }

    /// <summary>面の文字列(10 x 10 = 100 文字)を盤面にする。</summary>
    public void Load(string level)
    {
        if (level.Length != Cells) throw new ArgumentException($"level must have {Cells} characters, got {level.Length}");
        BoxCount = BoxesOnTarget = Moves = 0;
        Solved = false;
        LastPushFrom = LastPushTo = -1;
        for (var i = 0; i < Cells; i++)
        {
            var c = level[i];
            Walls[i] = c == '#';
            Targets[i] = c == '.' || c == '*' || c == '+';
            Boxes[i] = c == '$' || c == '*';
            if (c == '@' || c == '+') PlayerCell = i;
            if (Boxes[i]) BoxCount++;
            if (Boxes[i] && Targets[i]) BoxesOnTarget++;
        }
    }

    /// <summary>マス i の中身の番号。</summary>
    public int CellCode(int i)
    {
        if (Walls[i]) return Wall;
        if (i == PlayerCell) return Targets[i] ? PlayerOnTarget : Player;
        if (Boxes[i]) return Targets[i] ? BoxOnTarget : Box;
        return Targets[i] ? Target : Floor;
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        for (var i = 0; i < Cells; i++) sensor.AddObservation(CellCode(i));
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        var reward = StepPenalty + Move(actions.DiscreteActions[0]);
        Moves++;
        if (BoxesOnTarget == BoxCount)
        {
            Solved = true;
            AddReward(reward + SolvedReward);
            EndEpisode();
            return;
        }
        AddReward(reward);
        // 120 手での打ち切りは ML-Agents の MaxStep が行う(Python には打ち切りとして届く)
    }

    /// <summary>1 手動かし、箱の出入りの報酬を返す。</summary>
    float Move(int action)
    {
        LastPushFrom = LastPushTo = -1;
        if (action <= 0 || action > 4) return 0f;
        var row = PlayerCell / Size + RowStep[action];
        var col = PlayerCell % Size + ColStep[action];
        if (!Inside(row, col)) return 0f;
        var next = row * Size + col;
        if (Walls[next]) return 0f;
        if (!Boxes[next])
        {
            PlayerCell = next;
            return 0f;
        }
        // 箱を押す: 箱の先が盤面の中で、壁でも箱でもないときだけ
        var row2 = row + RowStep[action];
        var col2 = col + ColStep[action];
        if (!Inside(row2, col2)) return 0f;
        var beyond = row2 * Size + col2;
        if (Walls[beyond] || Boxes[beyond]) return 0f;
        Boxes[next] = false;
        Boxes[beyond] = true;
        PlayerCell = next;
        LastPushFrom = next;
        LastPushTo = beyond;
        var reward = 0f;
        if (Targets[next]) { BoxesOnTarget--; reward += BoxOffTargetPenalty; }
        if (Targets[beyond]) { BoxesOnTarget++; reward += BoxOnTargetReward; }
        return reward;
    }

    static bool Inside(int row, int col) => row >= 0 && row < Size && col >= 0 && col < Size;

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var a = actionsOut.DiscreteActions;
        a[0] = HeuristicAction != null ? HeuristicAction() : 0;
    }
}
