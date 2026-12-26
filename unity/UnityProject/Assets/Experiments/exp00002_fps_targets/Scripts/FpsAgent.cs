using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

/// <summary>
/// 一人称視点のカメラ画像だけを見て、部屋の中の的(まと)を探して撃つエージェント。
///
/// - 観測: 目の位置のカメラの画像(84 x 84 の RGB)。CameraSensorComponent が作る。位置などの数値は渡さない
/// - 行動(離散 4 つの枝。物理ステップ 5 回 = 0.1 秒ごとに選ぶ):
///   - 前後: 0 止まる / 1 前 / 2 後ろ
///   - 左右: 0 止まる / 1 左 / 2 右
///   - 向き: 0 そのまま / 1 左に小さく / 2 右に小さく / 3 左に大きく / 4 右に大きく
///   - 撃つ: 0 撃たない / 1 撃つ(前の発射から CooldownSeconds 秒たっていなければ撃てない)
/// - 報酬: 的に当てたら +1(その的は別の場所に出直す)。外したら -0.05
///   (回りながら撃ち続けるだけでも的には時々当たるので、狙ってから撃つ方が得になるようにする)
/// - エピソード: 一定の時間(MaxStep)で打ち切り。失敗の終了はない
/// </summary>
public class FpsAgent : Agent
{
    /// <summary>部屋(壁・床・的・明るさをまとめて持つ)。</summary>
    public FpsRoom Room;

    /// <summary>目の位置のカメラ。観測の画像と、撃つ向き(画面の中心)に使う。</summary>
    public Camera EyeCamera;

    /// <summary>歩く速さ(m/秒)。</summary>
    public float MoveSpeed = 4f;

    /// <summary>向きを変える速さ(度/秒)。小さい方と大きい方。</summary>
    public float TurnSpeedSmall = 30f, TurnSpeedLarge = 150f;

    /// <summary>撃ってから次に撃てるまでの時間(秒)。</summary>
    public float CooldownSeconds = 0.4f;

    /// <summary>
    /// 弾の太さ(半径、m)。画面の中心の線から少しずれていても当たる。
    /// 的の半径 0.5 と合わせて、8 m 先で左右 約 4.6 度の範囲が当たりになる。
    /// </summary>
    public float ShotRadius = 0.15f;

    /// <summary>外したときの罰。狙わずに撃ち続けるのを抑える。</summary>
    public float MissPenalty = 0.05f;

    /// <summary>このエピソードで当てた数(画面の表示と評価に使う)。</summary>
    public int Hits { get; private set; }

    /// <summary>このエピソードで撃った数。</summary>
    public int Shots { get; private set; }

    /// <summary>最後に撃った時刻と、当たったかどうか(画面に弾の線を描くのに使う)。</summary>
    public float LastShotTime { get; private set; } = -1f;
    public Vector3 LastShotFrom { get; private set; }
    public Vector3 LastShotTo { get; private set; }
    public bool LastShotHit { get; private set; }

    /// <summary>エピソードの始まりに呼ばれる処理(評価で、エピソードごとに乱数の種を決めるのに使う)。</summary>
    public System.Action BeforeEpisodeBegin;

    CharacterController controller;
    float cooldownLeft;

    /// <summary>
    /// 起動の引数 -frameStack N があれば、カメラの画像を直近 N 枚重ねて観測にする(exp00003 の記憶の比較)。
    /// 重ねる処理は ML-Agents の StackingSensor が行う(古い順にチャンネルの方向に並べ、エピソードの始めは 0 で埋める)。
    /// センサーは Agent の OnEnable で作られるので、その前(Awake)に枚数を決める。
    /// </summary>
    protected override void Awake()
    {
        var args = System.Environment.GetCommandLineArgs();
        var i = System.Array.IndexOf(args, "-frameStack");
        if (i >= 0 && i + 1 < args.Length)
            GetComponent<CameraSensorComponent>().ObservationStacks = int.Parse(args[i + 1]);
        base.Awake();
    }

    public override void Initialize()
    {
        controller = GetComponent<CharacterController>();
    }

    public override void OnEpisodeBegin()
    {
        BeforeEpisodeBegin?.Invoke();
        Hits = 0;
        Shots = 0;
        cooldownLeft = 0f;
        LastShotTime = -1f;

        // 部屋の見た目(壁・床の色、明るさ)を変え、自分と的を置き直す
        Room.RandomizeLooks();
        controller.enabled = false; // CharacterController は有効なままだと位置の書き換えが効かない
        transform.localPosition = Room.RandomAgentPosition();
        transform.localRotation = Quaternion.Euler(0, Random.Range(0f, 360f), 0);
        controller.enabled = true;
        Room.PlaceAllTargets(transform.localPosition);
        Room.FaceTargetsTo(transform.position);
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        // TakeActionsBetweenDecisions = true なので、物理ステップごと(0.02 秒)に呼ばれ、同じ行動を続ける
        var dt = Time.fixedDeltaTime;
        var a = actions.DiscreteActions;

        var forward = a[0] == 1 ? 1f : a[0] == 2 ? -1f : 0f;
        var strafe = a[1] == 1 ? -1f : a[1] == 2 ? 1f : 0f;
        var turn = a[2] switch
        {
            1 => -TurnSpeedSmall,
            2 => TurnSpeedSmall,
            3 => -TurnSpeedLarge,
            4 => TurnSpeedLarge,
            _ => 0f,
        };

        transform.Rotate(0, turn * dt, 0);
        var move = (transform.forward * forward + transform.right * strafe).normalized * MoveSpeed;
        controller.Move((move + Physics.gravity) * dt); // 重力で床に付けておく

        cooldownLeft -= dt;
        if (a[3] == 1 && cooldownLeft <= 0f) Shoot();

        // 的は板なので、いつも自分の方を向かせる(どこから見ても円に見える)
        Room.FaceTargetsTo(transform.position);
    }

    void Shoot()
    {
        cooldownLeft = CooldownSeconds;
        Shots++;

        var origin = EyeCamera.transform.position;
        var direction = EyeCamera.transform.forward;
        var hitSomething = Physics.SphereCast(origin, ShotRadius, direction, out var hit, 50f,
                                              ~0, QueryTriggerInteraction.Ignore);
        var target = hitSomething ? hit.collider.GetComponentInParent<FpsTarget>() : null;

        LastShotTime = Time.time;
        LastShotFrom = origin;
        LastShotTo = hitSomething ? hit.point : origin + direction * 30f;
        LastShotHit = target != null;

        if (target != null)
        {
            Hits++;
            AddReward(1f);
            Room.Respawn(target, transform.localPosition);
        }
        else
        {
            AddReward(-MissPenalty);
        }
    }

    /// <summary>手で動かすとき(学習なしで動作を確かめるとき)。W/S 前後、A/D 左右、←/→ 向き(Shift で大きく)、Space 撃つ。</summary>
    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var a = actionsOut.DiscreteActions;
        a[0] = Input.GetKey(KeyCode.W) ? 1 : Input.GetKey(KeyCode.S) ? 2 : 0;
        a[1] = Input.GetKey(KeyCode.A) ? 1 : Input.GetKey(KeyCode.D) ? 2 : 0;
        var large = Input.GetKey(KeyCode.LeftShift);
        a[2] = Input.GetKey(KeyCode.LeftArrow) ? (large ? 3 : 1)
             : Input.GetKey(KeyCode.RightArrow) ? (large ? 4 : 2) : 0;
        a[3] = Input.GetKey(KeyCode.Space) ? 1 : 0;
    }
}
