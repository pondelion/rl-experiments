using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

/// <summary>
/// 迷路の中で鍵を拾い、出口の扉を開けて、出口に着くエージェント。
///
/// - 観測(数値 84 個):
///   - 周りに 16 本の光線(真横から 22.5 度おき、全周)を飛ばし、1 本ごとに
///     [当たるまでの距離 / RayLength, 壁か, 鍵か, 扉か, 出口か](当たらなければ [1, 0, 0, 0, 0])= 80 個
///   - 鍵を持っているか、扉が開いたか、向きの sin・cos = 4 個
///   位置(座標)は渡さない。迷路の全体図も見えない
/// - 行動(離散 2 つの枝。物理ステップ 5 回 = 0.1 秒ごとに選ぶ):
///   - 前後: 0 止まる / 1 前 / 2 後ろ
///   - 向き: 0 そのまま / 1 左 / 2 右
/// - 鍵: 近づく(0.9 m)と拾う。扉: 鍵を持って近づく(1.3 m)と開く。出口: 出口の部屋の中心に近づく(1 m)と着く
/// - 報酬: 出口に着いたら +1(そこでエピソードを終える)だけ。鍵・扉には報酬を出さない(報酬が少ない課題にするため)
/// - エピソード: 一定の時間(MaxStep)で打ち切り
///
/// 迷路の選び方(Python から EnvironmentParameters で渡す。エピソードの始めに読む):
/// - maze_size: 迷路の大きさ(部屋の数 / 1 辺)
/// - layout_count > 0: 番号 layout_offset 〜 layout_offset + layout_count - 1 の中から毎回ランダムに選ぶ(学習用)
/// - layout_count = 0: layout_offset から順に 1 つずつ使う(評価用。layout_epoch が変わったら layout_offset に戻る)
/// - max_steps: 打ち切りまでの物理ステップの数
/// - room_bonus: 切り分け用。エピソードの中で初めて入った部屋ごとの報酬(既定 0)
/// </summary>
public class MazeAgent : Agent
{
    public MazeRoom Room;

    /// <summary>歩く速さ(m/秒)と、向きを変える速さ(度/秒)。</summary>
    public float MoveSpeed = 3f, TurnSpeed = 180f;

    /// <summary>光線の本数と長さ(m)。</summary>
    public int RayCount = 16;
    public float RayLength = 12f;

    public bool HasKey { get; private set; }
    public bool DoorOpened { get; private set; }
    public bool ReachedExit { get; private set; }

    /// <summary>今のエピソードで進めた物理ステップの数(エピソードの始めに 0 に戻る前の値を評価で読む)。</summary>
    public int EpisodeSteps { get; private set; }

    /// <summary>最後の判断で飛ばした光線の結果(画面の表示用)。距離(m)と、当たった物(0 なし, 1 壁, 2 鍵, 3 扉, 4 出口)。</summary>
    public float[] RayDistances { get; private set; }
    public int[] RayKinds { get; private set; }

    /// <summary>エピソードの始めに呼ばれる処理(Unity の中だけでの評価で、迷路の番号を決めるのに使う)。</summary>
    public System.Func<int> OverrideLayout;

    /// <summary>Python からの指定がないとき(ブラウザのデモ)の迷路の大きさ。</summary>
    public int DefaultSize = 6;

    CharacterController controller;
    int moveAction, turnAction;
    int sequentialIndex;
    float lastEpoch = float.NaN;

    public override void Initialize()
    {
        controller = GetComponent<CharacterController>();
        RayDistances = new float[RayCount];
        RayKinds = new int[RayCount];
    }

    /// <summary>今のエピソードで入った部屋(探索の広さの記録用。観測には入れない)。</summary>
    readonly bool[,] visited = new bool[MazeRoom.MaxSize, MazeRoom.MaxSize];
    int visitedCount;

    /// <summary>前のエピソードで入った部屋の割合(評価・画面の表示用)。</summary>
    public float LastVisitedFraction { get; private set; }

    public override void OnEpisodeBegin()
    {
        // 前のエピソードで入った部屋の割合を Python に送る(ML-Agents の StatsRecorder。値は 1 エピソードごとに 1 つ)
        if (EpisodeSteps > 0 && Room.Size > 0)
        {
            LastVisitedFraction = (float)visitedCount / (Room.Size * Room.Size);
            Academy.Instance.StatsRecorder.Add("visited_fraction", LastVisitedFraction, StatAggregationMethod.Histogram);
        }
        System.Array.Clear(visited, 0, visited.Length);
        visitedCount = 0;

        var p = Academy.Instance.EnvironmentParameters;
        var size = Mathf.RoundToInt(p.GetWithDefault("maze_size", DefaultSize));
        var offset = Mathf.RoundToInt(p.GetWithDefault("layout_offset", 3_000_000));
        var count = Mathf.RoundToInt(p.GetWithDefault("layout_count", 1_000_000));
        var epoch = p.GetWithDefault("layout_epoch", 0);
        // 打ち切りまでの物理ステップの数(Python から変えられる。指定がなければ場面の値)
        MaxStep = Mathf.RoundToInt(p.GetWithDefault("max_steps", MaxStep));
        roomBonus = p.GetWithDefault("room_bonus", 0f);
        if (epoch != lastEpoch)
        {
            lastEpoch = epoch;
            sequentialIndex = 0;
        }
        int layout;
        if (OverrideLayout != null) layout = OverrideLayout();
        else if (count > 0) layout = offset + Random.Range(0, count);
        else layout = offset + sequentialIndex++;
        Room.Generate(layout, size);

        HasKey = DoorOpened = ReachedExit = false;
        EpisodeSteps = 0;
        moveAction = turnAction = 0;
        controller.enabled = false;  // CharacterController は有効なまま位置を書き換えられない
        transform.localPosition = Room.CellCenter(Room.StartCell) + Vector3.up * controller.height / 2;
        transform.localRotation = Quaternion.Euler(0, Room.StartYaw, 0);
        controller.enabled = true;
        MarkVisited();
    }

    void MarkVisited()
    {
        var cell = Room.CellOf(transform.localPosition);
        if (cell.x < 0 || cell.y < 0 || cell.x >= Room.Size || cell.y >= Room.Size || visited[cell.y, cell.x]) return;
        visited[cell.y, cell.x] = true;
        visitedCount++;
        // 切り分け用: このエピソードで初めて入った部屋に報酬(本当の位置を使う理想的な「珍しさ」。既定は 0 で出さない)
        if (visitedCount > 1 && roomBonus > 0) AddReward(roomBonus);
    }

    float roomBonus;

    public override void CollectObservations(VectorSensor sensor)
    {
        // 光線は体の中心の高さ(0.8 m)から水平に飛ばす。鍵(0.6〜1.0 m)・出口の柱(0〜1.5 m)・壁と扉(0〜2 m)に当たる
        var origin = transform.position;
        for (var i = 0; i < RayCount; i++)
        {
            var direction = Quaternion.Euler(0, 360f * i / RayCount, 0) * transform.forward;
            if (Physics.Raycast(origin, direction, out var hit, RayLength) && hit.collider.transform != transform)
            {
                var t = hit.collider.transform;
                var kind = t == Room.Key ? 2 : t == Room.Door ? 3 : t == Room.Exit ? 4 : 1;
                sensor.AddObservation(hit.distance / RayLength);
                sensor.AddObservation(kind == 1 ? 1f : 0f);  // 壁
                sensor.AddObservation(kind == 2 ? 1f : 0f);
                sensor.AddObservation(kind == 3 ? 1f : 0f);
                sensor.AddObservation(kind == 4 ? 1f : 0f);
                RayDistances[i] = hit.distance;
                RayKinds[i] = kind;
            }
            else
            {
                RayDistances[i] = RayLength;
                RayKinds[i] = 0;
                sensor.AddObservation(1f);
                sensor.AddObservation(0f);
                sensor.AddObservation(0f);
                sensor.AddObservation(0f);
                sensor.AddObservation(0f);
            }
        }
        sensor.AddObservation(HasKey ? 1f : 0f);
        sensor.AddObservation(DoorOpened ? 1f : 0f);
        var yaw = transform.eulerAngles.y * Mathf.Deg2Rad;
        sensor.AddObservation(Mathf.Sin(yaw));
        sensor.AddObservation(Mathf.Cos(yaw));
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        // DecisionRequester の TakeActionsBetweenDecisions で、判断の間の物理ステップごとにも同じ行動で呼ばれる
        moveAction = actions.DiscreteActions[0];
        turnAction = actions.DiscreteActions[1];
        var dt = Time.fixedDeltaTime;
        var turn = turnAction == 1 ? -1 : turnAction == 2 ? 1 : 0;
        transform.Rotate(0, turn * TurnSpeed * dt, 0);
        var move = moveAction == 1 ? 1 : moveAction == 2 ? -1 : 0;
        controller.Move((transform.forward * move * MoveSpeed + Vector3.down * 2f) * dt);
        EpisodeSteps = StepCount;
        MarkVisited();

        var position = transform.localPosition;
        if (!HasKey && Flat(position - Room.Key.localPosition) < 0.9f)
        {
            HasKey = true;
            Room.Key.gameObject.SetActive(false);
        }
        if (HasKey && !DoorOpened && Flat(position - Room.Door.localPosition) < 1.3f)
        {
            DoorOpened = true;
            Room.Door.gameObject.SetActive(false);
        }
        if (DoorOpened && Flat(position - Room.CellCenter(Room.ExitCell)) < 1f)
        {
            ReachedExit = true;
            AddReward(1f);
            EndEpisode();
        }
    }

    /// <summary>高さを除いた距離。</summary>
    static float Flat(Vector3 v) => new Vector2(v.x, v.z).magnitude;

    /// <summary>
    /// true なら、人の操作の代わりに参照用の制御(迷路の地図を知っていて最短の道を進む)で動く。
    /// 課題が解けることの確認と、地図を知っているときにかかる時間の目安に使う(学習した方策には地図は渡さない)。
    /// </summary>
    public bool UseOracle;

    /// <summary>true なら、人の操作の代わりに、判断ごとに前後・向きを一様にランダムに選ぶ(デモで学習した方策と比べる用)。</summary>
    public bool UseRandom;

    /// <summary>
    /// 参照用の制御: 鍵を持つまでは鍵の部屋、その後は出口の部屋へ、最短の道の次の部屋の中心に向かう。
    /// 角で壁に引っかからないよう、今の部屋の中心と次の部屋の中心を結ぶ線から 0.5 m 以上離れていたら、先に今の部屋の中心へ向かう。
    /// 向きの差が 10 度より大きければ回り、45 度より小さければ前に進む。
    /// </summary>
    void OracleActions(ActionSegment<int> a)
    {
        var position = transform.localPosition;
        var cell = Room.CellOf(position);
        var goal = HasKey ? Room.ExitCell : Room.KeyCell;
        var here = Room.CellCenter(cell);
        var next = Room.CellCenter(Room.NextCellToward(cell, goal));
        var flat = new Vector3(position.x, 0, position.z);
        var waypoint = next;
        var line = next - here;
        if (line.sqrMagnitude > 1e-4f)
        {
            var offLine = Vector3.Cross(line.normalized, flat - here).magnitude;  // 線からの距離
            if (offLine > 0.5f) waypoint = here;
        }
        var to = waypoint - flat;
        var angle = Vector3.SignedAngle(Vector3.ProjectOnPlane(transform.forward, Vector3.up), to, Vector3.up);
        a[1] = angle > 10f ? 2 : angle < -10f ? 1 : 0;
        a[0] = Mathf.Abs(angle) < 45f && to.magnitude > 0.1f ? 1 : 0;
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var a = actionsOut.DiscreteActions;
        if (UseOracle)
        {
            OracleActions(a);
            return;
        }
        if (UseRandom)
        {
            a[0] = UnityEngine.Random.Range(0, 3);  // 止まる・前・後ろ
            a[1] = UnityEngine.Random.Range(0, 3);  // そのまま・左・右
            return;
        }
        a[0] = Input.GetKey(KeyCode.W) || Input.GetKey(KeyCode.UpArrow) ? 1 : Input.GetKey(KeyCode.S) || Input.GetKey(KeyCode.DownArrow) ? 2 : 0;
        a[1] = Input.GetKey(KeyCode.A) || Input.GetKey(KeyCode.LeftArrow) ? 1 : Input.GetKey(KeyCode.D) || Input.GetKey(KeyCode.RightArrow) ? 2 : 0;
    }
}
