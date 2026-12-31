using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Franka Panda の腕(ArmBuilder が組み立てた ArticulationBody の木)を動かす。
///
/// - 関節 7 つは、目標の角度・速度を力の上限(URDF の effort)の中で追うばねと減衰の駆動(stiffness・damping は下の値)。
///   目標は関節の可動域の中に切り、関節の速さは URDF の velocity までにする。重力の分の力は足す(実機の制御器も重力を打ち消している)
/// - 手先の目標(位置・向き)を与えると、毎回の物理の刻みで、手先の速さ = 利得 × ずれ(Franka の手先の速さの上限 1.7 m/s・2.5 rad/s で切る)を、
///   ヤコビアン(関節の軸と位置から幾何的に求める)の減衰最小二乗で関節の速さに直し、今の関節の角度から 1 刻みぶん進めた角度を目標にする(微分の逆運動学)
/// - 指 2 本は、同じ開きの目標を追う(実機は機械的に連動している)
/// - 腕のリンクどうしはぶつからない(実機の自己干渉は制御側で避けるため、ここでは当たり判定を切る)。物とはぶつかる
/// </summary>
public class ArmController : MonoBehaviour
{
    public ArticulationBody Root;
    public ArticulationBody[] Joints;    // 関節 1〜7(根元から)
    public ArticulationBody[] Fingers;   // 左・右の指
    public float[] JointSign;            // 関節の向き(+1 / -1)。URDF の正の回転を Unity の駆動の向きに直す(ArmBuilder が決める)
    public Transform Tcp;                // 手先の枠(指の間の、掴む位置)
    public float Stiffness = 20000f;     // 関節の駆動 [N·m / rad 相当]
    public float Damping = 400f;
    public float FingerStiffness = 2000f;
    public float FingerDamping = 50f;
    public float IkDamping = 0.05f;      // 減衰最小二乗の λ
    public float IkGain = 10f;           // 手先の速さ = 利得 × ずれ [1/s]
    public float MaxTcpSpeed = 1.7f;     // 手先の速さの上限 [m/s](Franka の仕様の値)
    public float MaxTcpAngSpeed = 2.5f;  // 手先の回る速さの上限 [rad/s](Franka の仕様の値)
    readonly List<float> gravity = new List<float>();
    readonly List<int> dofStart = new List<int>();

    Vector3 targetPos;
    Quaternion targetRot;
    bool hasTarget;
    float[] q;                           // 関節の目標の角度 [rad](URDF の向き)

    void Awake()
    {
        IgnoreSelfCollisions();
        q = new float[Joints.Length];
        for (var i = 0; i < Joints.Length; i++) q[i] = JointAngle(i);
    }

    /// <summary>腕のリンクどうしの当たり判定を切る。</summary>
    public void IgnoreSelfCollisions()
    {
        var cols = GetComponentsInChildren<Collider>();
        for (var i = 0; i < cols.Length; i++)
        for (var j = i + 1; j < cols.Length; j++)
            Physics.IgnoreCollision(cols[i], cols[j]);
    }

    /// <summary>関節 i の今の角度 [rad](URDF の向き)。</summary>
    public float JointAngle(int i) => JointSign[i] * Joints[i].jointPosition[0];

    public float JointVelocity(int i) => JointSign[i] * Joints[i].jointVelocity[0];

    /// <summary>指の開き(2 本の合計) [m]。</summary>
    public float FingerWidth => Fingers[0].jointPosition[0] + Fingers[1].jointPosition[0];

    /// <summary>関節を決めた角度 [rad] に置く(エピソードの始め。速度は 0、目標も同じ角度にする)。</summary>
    public void Teleport(float[] angles, float fingerWidth)
    {
        q ??= new float[Joints.Length];   // エディタの確かめ(再生せずに呼ぶ)では Awake が走らない
        for (var i = 0; i < Joints.Length; i++)
        {
            q[i] = angles[i];
            Joints[i].jointPosition = new ArticulationReducedSpace(JointSign[i] * angles[i]);
            Joints[i].jointVelocity = new ArticulationReducedSpace(0f);
            SetDrive(Joints[i], JointSign[i] * angles[i] * Mathf.Rad2Deg, Stiffness, Damping);
        }
        foreach (var f in Fingers)
        {
            f.jointPosition = new ArticulationReducedSpace(fingerWidth / 2);
            f.jointVelocity = new ArticulationReducedSpace(0f);
        }
        SetGripper(fingerWidth);
        hasTarget = false;
    }

    /// <summary>関節の目標の角度 [rad] を直接与える(逆運動学を使わないとき)。</summary>
    public void SetJointTargets(float[] angles)
    {
        hasTarget = false;
        for (var i = 0; i < Joints.Length; i++) q[i] = ClampJoint(i, angles[i]);
        for (var i = 0; i < Joints.Length; i++) SetDrive(Joints[i], JointSign[i] * q[i] * Mathf.Rad2Deg, Stiffness, Damping);
    }

    /// <summary>手先の目標の位置・向き(ワールド)を与える。物理の刻みごとに逆運動学で追う。</summary>
    public void SetTcpTarget(Vector3 pos, Quaternion rot)
    {
        targetPos = pos;
        targetRot = rot;
        hasTarget = true;
    }

    /// <summary>指の開き(2 本の合計)の目標 [m]。0 = 閉じる、0.08 = 全開。</summary>
    public void SetGripper(float width)
    {
        var w = Mathf.Clamp(width, 0f, 0.08f) / 2;
        foreach (var f in Fingers) SetDrive(f, w, FingerStiffness, FingerDamping);
    }

    public bool ManualStep;              // true なら FixedUpdate では動かさない(学習で、物理を手で刻むとき)

    void FixedUpdate()
    {
        if (!ManualStep) Step(Time.fixedDeltaTime);
    }

    /// <summary>物理の 1 刻みぶん、逆運動学で関節の目標を直す(エディタの確かめでは手で呼ぶ)。</summary>
    public void Step(float dt)
    {
        CompensateGravity();
        if (!hasTarget) return;
        // この刻みで動かす手先の量 = 手先の速さ(利得 × ずれ、上限で切る)× 刻みの時間(ワールド)
        var dp = Vector3.ClampMagnitude(IkGain * (targetPos - Tcp.position), MaxTcpSpeed) * dt;
        (targetRot * Quaternion.Inverse(Tcp.rotation)).ToAngleAxis(out var ang, out var axis);
        if (ang > 180f) ang -= 360f;
        var dw = float.IsNaN(axis.x) || float.IsInfinity(axis.x) ? Vector3.zero
            : axis.normalized * (Mathf.Min(Mathf.Abs(IkGain * ang * Mathf.Deg2Rad), MaxTcpAngSpeed) * Mathf.Sign(ang) * dt);
        var e = new[] { dp.x, dp.y, dp.z, dw.x, dw.y, dw.z };
        var n = Joints.Length;
        var J = Jacobian();
        // dq = Jᵀ (J Jᵀ + λ² I)⁻¹ e
        var A = new float[6, 6];
        for (var r = 0; r < 6; r++)
        for (var c = 0; c < 6; c++)
        {
            var s = 0f;
            for (var k = 0; k < n; k++) s += J[r, k] * J[c, k];
            A[r, c] = s + (r == c ? IkDamping * IkDamping : 0f);
        }
        var y = Solve(A, e);
        for (var i = 0; i < n; i++)
        {
            var dq = 0f;
            for (var r = 0; r < 6; r++) dq += J[r, i] * y[r];
            var vmax = Joints[i].maxJointVelocity * dt;   // [rad](ArmBuilder が URDF の速度の上限を入れる)
            var cur = JointAngle(i);
            q[i] = ClampJoint(i, cur + Mathf.Clamp(dq, -vmax, vmax));   // 今の(測った)角度から直す(目標に足し続けると、追いつかない分が溜まって行き過ぎる)
            // 目標の速度も与える(与えないと、減衰の項が動きを止める向きに働く)
            SetDrive(Joints[i], JointSign[i] * q[i] * Mathf.Rad2Deg, Stiffness, Damping, JointSign[i] * (q[i] - cur) / dt * Mathf.Rad2Deg);
        }
    }

    /// <summary>関節(指も)に、重力を打ち消す力を足す(物理の刻みごとに入れ直す)。</summary>
    void CompensateGravity()
    {
        Root.GetJointGravityForces(gravity);
        Root.GetDofStartIndices(dofStart);
        foreach (var b in Joints) b.jointForce = new ArticulationReducedSpace(gravity[dofStart[b.index]]);
        foreach (var b in Fingers) b.jointForce = new ArticulationReducedSpace(gravity[dofStart[b.index]]);
    }

    /// <summary>幾何的なヤコビアン J (6 × 7): 回転の関節 i の列 = [z_i × (p - o_i); z_i](関節の今の姿勢から。p は手先、o_i は関節の位置)。</summary>
    public float[,] Jacobian()
    {
        var n = Joints.Length;
        var J = new float[6, n];
        for (var i = 0; i < n; i++)
        {
            var z = JointAxisWorld(i);
            var o = Joints[i].transform.TransformPoint(Joints[i].anchorPosition);
            var lin = Vector3.Cross(z, Tcp.position - o);
            J[0, i] = lin.x; J[1, i] = lin.y; J[2, i] = lin.z;
            J[3, i] = z.x; J[4, i] = z.y; J[5, i] = z.z;
        }
        return J;
    }

    /// <summary>関節 i の、URDF の角度を増やしたときの回転の軸(ワールド。回転の行列の式 R(軸, 角度) の意味での軸)。
    /// anchor の x 軸は URDF の軸 a を M で移したもの(ArmBuilder)。R_unity = M R(a, θ) Mᵀ = R(−M a, θ)(M は鏡映)なので、軸は −(anchor の x 軸)。
    /// 関節の駆動の向き(JointSign)によらない。</summary>
    public Vector3 JointAxisWorld(int i) => -(Joints[i].transform.rotation * (Joints[i].anchorRotation * Vector3.right));

    float ClampJoint(int i, float v)
    {
        var d = Joints[i].xDrive;
        float lo = d.lowerLimit * Mathf.Deg2Rad * JointSign[i], hi = d.upperLimit * Mathf.Deg2Rad * JointSign[i];
        return Mathf.Clamp(v, Mathf.Min(lo, hi), Mathf.Max(lo, hi));
    }

    static void SetDrive(ArticulationBody b, float target, float stiffness, float damping, float targetVelocity = 0f)
    {
        var d = b.xDrive;
        d.target = target;
        d.targetVelocity = targetVelocity;
        d.stiffness = stiffness;
        d.damping = damping;
        b.xDrive = d;
    }

    /// <summary>6 × 6 の連立一次方程式をガウスの消去法(部分ピボット)で解く。</summary>
    static float[] Solve(float[,] A, float[] b)
    {
        const int N = 6;
        var m = new float[N, N + 1];
        for (var r = 0; r < N; r++)
        {
            for (var c = 0; c < N; c++) m[r, c] = A[r, c];
            m[r, N] = b[r];
        }
        for (var c = 0; c < N; c++)
        {
            var p = c;
            for (var r = c + 1; r < N; r++) if (Mathf.Abs(m[r, c]) > Mathf.Abs(m[p, c])) p = r;
            for (var k = 0; k <= N; k++) (m[c, k], m[p, k]) = (m[p, k], m[c, k]);
            for (var r = 0; r < N; r++)
            {
                if (r == c) continue;
                var f = m[r, c] / m[c, c];
                for (var k = c; k <= N; k++) m[r, k] -= f * m[c, k];
            }
        }
        var x = new float[N];
        for (var r = 0; r < N; r++) x[r] = m[r, N] / m[r, r];
        return x;
    }
}
