using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// マグカップを掛け具に掛ける課題の、1 つの場(机・腕・物)の物と判定。座標は場の根元(腕の根元、机の面の高さ)が原点、z が前、y が上。
///
/// - Generate(seed): 物の番号から、マグカップ(大きさ・取っ手の形・質量・色)と掛け具(棒の高さ・長さ・傾き・向き)と置き場所を作る
///   - マグカップ: 壁は 16 枚の箱の輪、底は凸の円柱、取っ手は縦の面の円弧(箱 9 つ)。どれも Rigidbody 1 つにまとめた当たり判定(摩擦で掴む)
///   - 掛け具: 台・柱と、柱から斜め上に突き出た棒(カプセル)。動かない
/// - キーポイント(正解): マグカップの取っ手の輪の中心(取っ手と壁の間の穴の中心)・口の中心・底の中心、掛け具の棒の先・根元
/// - Evaluate: 1 回の判断ごとの報酬と、成功・失敗の判定(報酬の計算には正解の位置を使う。観測には入れない)
/// </summary>
public class MugTask : MonoBehaviour
{
    public ArmController Arm;
    public Material MugMaterial, HookMaterial;
    public PhysicsMaterial MugPhysics, HookPhysics;

    // 報酬・判定の値
    public const float RodRadius = 0.006f;
    public const float SuccessHoldSeconds = 1f, DecisionSeconds = 0.1f;
    public const float MaxStepReward = 2.75f;   // 1 回の判断の報酬の最大(掛かったあとの段)

    // 作った物
    public Rigidbody Mug { get; private set; }
    Transform hook;
    float mugRadius, mugHeight, wall;
    Vector3 openingLocal;          // 取っ手の輪の中心(マグカップの枠)
    Vector3 rodRootLocal, rodDirLocal; float rodLength;   // 掛け具の枠
    readonly List<Collider> mugColliders = new List<Collider>();
    readonly List<Collider> hookColliders = new List<Collider>();
    int stableSteps;
    public bool LeftContact, RightContact, ArmContact, TableContact;
    public Collider Table;

    public void Generate(int seed)
    {
        var rng = new System.Random(seed);
        float U(float a, float b) => a + (float)rng.NextDouble() * (b - a);
        if (Mug != null) Remove(Mug.gameObject);
        if (hook != null) Remove(hook.gameObject);
        mugColliders.Clear(); hookColliders.Clear();
        stableSteps = 0;

        // 置き場所: 掛け具の台とマグカップが 0.2 m 以上離れるまで引き直す
        Vector2 mugXZ, hookXZ;
        do
        {
            mugXZ = new Vector2(U(-0.25f, 0.25f), U(0.35f, 0.55f));
            hookXZ = new Vector2(U(-0.3f, 0.3f), U(0.5f, 0.7f));
        } while ((mugXZ - hookXZ).magnitude < 0.2f);

        // 掛け具
        var color = Color.HSVToRGB(U(0f, 1f), U(0.1f, 0.5f), U(0.3f, 0.8f));
        hook = new GameObject("Hook").transform;
        hook.SetParent(transform, false);
        hook.localPosition = new Vector3(hookXZ.x, 0f, hookXZ.y);
        hook.localRotation = Quaternion.Euler(0f, 180f + U(-75f, 75f), 0f);   // 棒は腕の方(-z)を向く ± 75°
        var rodHeight = U(0.20f, 0.26f);
        AddBox(hook, hookColliders, new Vector3(0f, 0.006f, 0f), new Vector3(0.12f, 0.012f, 0.12f), Quaternion.identity, HookMaterial, color, HookPhysics);
        AddBox(hook, hookColliders, new Vector3(0f, (rodHeight + 0.03f) / 2, 0f), new Vector3(0.024f, rodHeight + 0.03f, 0.024f), Quaternion.identity, HookMaterial, color, HookPhysics);
        var tilt = U(10f, 25f) * Mathf.Deg2Rad;
        rodDirLocal = new Vector3(0f, Mathf.Sin(tilt), Mathf.Cos(tilt));
        rodRootLocal = new Vector3(0f, rodHeight, 0.012f);
        rodLength = U(0.08f, 0.12f);
        var rod = GameObject.CreatePrimitive(PrimitiveType.Capsule);
        rod.name = "Rod";
        rod.transform.SetParent(hook, false);
        rod.transform.localPosition = rodRootLocal + rodDirLocal * (rodLength / 2);
        rod.transform.localRotation = Quaternion.FromToRotation(Vector3.up, rodDirLocal);
        rod.transform.localScale = new Vector3(2 * RodRadius, rodLength / 2, 2 * RodRadius);
        Paint(rod, HookMaterial, color);
        rod.GetComponent<Collider>().sharedMaterial = HookPhysics;
        hookColliders.Add(rod.GetComponent<Collider>());

        // マグカップ(枠: 底の中心が原点、取っ手は +x)
        mugRadius = U(0.035f, 0.045f);
        mugHeight = U(0.085f, 0.11f);
        wall = 0.006f;
        color = Color.HSVToRGB(U(0f, 1f), U(0.2f, 0.9f), U(0.4f, 1f));
        var mug = new GameObject("Mug");
        mug.transform.SetParent(transform, false);
        mug.transform.localPosition = new Vector3(mugXZ.x, 0.0005f, mugXZ.y);
        mug.transform.localRotation = Quaternion.Euler(0f, U(0f, 360f), 0f);
        const int n = 16;
        var mid = mugRadius - wall / 2;
        var seg = 2 * mid * Mathf.Tan(Mathf.PI / n) + 0.002f;
        for (var k = 0; k < n; k++)
        {
            var a = 2 * Mathf.PI * k / n;
            var radial = new Vector3(Mathf.Cos(a), 0f, Mathf.Sin(a));
            AddBox(mug.transform, mugColliders, radial * mid + Vector3.up * (mugHeight / 2), new Vector3(seg, mugHeight, wall),
                   Quaternion.LookRotation(radial, Vector3.up), MugMaterial, color, MugPhysics);
        }
        var bottom = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        bottom.name = "Bottom";
        DestroyImmediate(bottom.GetComponent<Collider>());   // Destroy だとフレームの終わりまで残り、同じフレームの物理に入る
        bottom.transform.SetParent(mug.transform, false);
        bottom.transform.localPosition = new Vector3(0f, 0.004f, 0f);
        bottom.transform.localScale = new Vector3(2 * (mugRadius - wall / 2), 0.004f, 2 * (mugRadius - wall / 2));
        var bc = bottom.AddComponent<MeshCollider>();
        bc.sharedMesh = bottom.GetComponent<MeshFilter>().sharedMesh;
        bc.convex = true;
        bc.sharedMaterial = MugPhysics;
        Paint(bottom, MugMaterial, color);
        mugColliders.Add(bc);
        // 取っ手: 中心 (cx, cy)、半径 rho の円弧(100° → -100°)。両端は壁にめり込ませる
        var rho = U(0.026f, 0.034f);
        var cx = mugRadius + 0.17f * rho - 0.003f;
        var cy = Mathf.Min(mugHeight * 0.55f, mugHeight - 0.004f - 0.985f * rho);
        const int m = 9;
        for (var k = 0; k < m; k++)
        {
            float t0 = Mathf.Deg2Rad * Mathf.Lerp(100f, -100f, k / (float)m), t1 = Mathf.Deg2Rad * Mathf.Lerp(100f, -100f, (k + 1) / (float)m);
            var p0 = new Vector3(cx + rho * Mathf.Cos(t0), cy + rho * Mathf.Sin(t0), 0f);
            var p1 = new Vector3(cx + rho * Mathf.Cos(t1), cy + rho * Mathf.Sin(t1), 0f);
            var d = p1 - p0;
            AddBox(mug.transform, mugColliders, (p0 + p1) / 2, new Vector3(d.magnitude + 0.004f, 0.009f, 0.012f),
                   Quaternion.Euler(0f, 0f, Mathf.Atan2(d.y, d.x) * Mathf.Rad2Deg), MugMaterial, color, MugPhysics);
        }
        openingLocal = new Vector3((mugRadius + cx + rho - 0.0045f) / 2, cy, 0f);
        Mug = mug.AddComponent<Rigidbody>();
        Mug.mass = U(0.25f, 0.35f);
        Mug.collisionDetectionMode = CollisionDetectionMode.ContinuousSpeculative;
        Mug.solverIterations = 32;
        Mug.solverVelocityIterations = 8;
        var probe = mug.AddComponent<MugContacts>();
        probe.Task = this;
        // 腕の根元は机に固定されているので、机との当たり判定は切る(腕の根元と机が常に触れている)
        foreach (var c in Arm.Root.GetComponentsInChildren<Collider>())
            if (c.attachedArticulationBody == Arm.Root) Physics.IgnoreCollision(c, Table);
    }

    /// <summary>物を消す(すぐに物理から外す。エディタの確かめでは DestroyImmediate)。</summary>
    static void Remove(GameObject g)
    {
        g.SetActive(false);
        if (Application.isPlaying) Destroy(g); else DestroyImmediate(g);
    }

    /// <summary>エディタの確かめ用: マグカップの寸法(半径、高さ、壁の厚み)。</summary>
    public (float radius, float height, float wall) MugSize => (mugRadius, mugHeight, wall);
    /// <summary>エディタの確かめ用: 棒の向き(ワールド)と長さ。</summary>
    public (Vector3 dir, float length) Rod => (hook.TransformDirection(rodDirLocal), rodLength);

    static void AddBox(Transform parent, List<Collider> list, Vector3 pos, Vector3 size, Quaternion rot, Material mat, Color color, PhysicsMaterial phys)
    {
        var box = GameObject.CreatePrimitive(PrimitiveType.Cube);
        box.transform.SetParent(parent, false);
        box.transform.localPosition = pos;
        box.transform.localRotation = rot;
        box.transform.localScale = size;
        Paint(box, mat, color);
        var c = box.GetComponent<Collider>();
        c.sharedMaterial = phys;
        list.Add(c);
    }

    static MaterialPropertyBlock block;   // 初めて使うときに作る(クラスの初期化の中では作れない)
    static void Paint(GameObject g, Material mat, Color color)
    {
        var r = g.GetComponent<MeshRenderer>();
        r.sharedMaterial = mat;
        block ??= new MaterialPropertyBlock();
        block.SetColor("_BaseColor", color);
        r.SetPropertyBlock(block);
    }

    // ---- キーポイント(場の枠) ----
    public Vector3 Local(Vector3 world) => transform.InverseTransformPoint(world);
    public Vector3 MugOpening => Mug.transform.TransformPoint(openingLocal);
    public Vector3 MugRim => Mug.transform.TransformPoint(new Vector3(0f, mugHeight, 0f));
    public Vector3 MugBottom => Mug.transform.position;
    public Vector3 RodTip => hook.TransformPoint(rodRootLocal + rodDirLocal * rodLength);
    public Vector3 RodRoot => hook.TransformPoint(rodRootLocal);

    /// <summary>正解のキーポイント 5 つ(ワールド)。順: 取っ手の輪の中心、口の中心、底の中心、棒の先、棒の根元。</summary>
    public Vector3[] Keypoints() => new[] { MugOpening, MugRim, MugBottom, RodTip, RodRoot };

    public void ClearContacts() { LeftContact = RightContact = ArmContact = TableContact = false; }

    /// <summary>MugContacts が呼ぶ: マグカップが何に触れているか。</summary>
    public void OnMugContact(Collider other)
    {
        var ab = other.attachedArticulationBody;
        if (ab != null)
        {
            if (ab == Arm.Fingers[0]) LeftContact = true;
            else if (ab == Arm.Fingers[1]) RightContact = true;
            else ArmContact = true;
        }
        else if (other == Table) TableContact = true;
    }

    /// <summary>1 回の判断の報酬と終わり。(報酬, 成功, 失敗(机から落ちた))。</summary>
    public (float reward, bool success, bool failed) Evaluate(Vector3 tcpWorld)
    {
        var grasped = LeftContact && RightContact;
        // 手先 → 口の縁(壁の厚みの中ほど、口から 1.5 cm 下)の最も近い点
        var tl = Mug.transform.InverseTransformPoint(tcpWorld);
        var radial = new Vector3(tl.x, 0f, tl.z);
        radial = radial.sqrMagnitude < 1e-8f ? Vector3.right : radial.normalized;
        var rimPoint = Mug.transform.TransformPoint(radial * (mugRadius - wall / 2) + Vector3.up * (mugHeight - 0.015f));
        var reach = 1f - Tanh(10f * (tcpWorld - rimPoint).magnitude);
        // 取っ手の輪の中心 → 棒の 6 割の位置の少し下(掛かったとき、輪の中心は棒より下になる)
        var opening = MugOpening;
        var dir = hook.TransformDirection(rodDirLocal);
        var hangTarget = RodRoot + dir * (0.6f * rodLength) + Vector3.down * 0.02f;
        var hang = 1f - Tanh(10f * (opening - hangTarget).magnitude);
        var lowest = float.MaxValue;
        foreach (var c in mugColliders) lowest = Mathf.Min(lowest, c.bounds.min.y);
        lowest -= transform.position.y;
        var lifted = lowest > 0.02f;
        // 輪が棒に掛かっている: 輪の中心の、棒の軸の上の位置が 15〜100 %、軸からの距離が 4.5 cm 以内
        var rel = opening - RodRoot;
        var s = Vector3.Dot(rel, dir);
        var onRod = s > 0.15f * rodLength && s < rodLength && (rel - s * dir).magnitude < 0.045f;
        float reward;
        if (onRod && lifted)
            reward = 1f + 0.25f + hang + 0.5f * (LeftContact || RightContact ? 0f : 1f);
        else
            reward = reach + 0.25f * (grasped ? 1f : 0f) + ((grasped || lifted) ? hang : 0f);
        // 成功: 掛け具だけで支えられたまま 1 秒(揺れていてもよい。棒の上では摩擦で揺れがほとんど減らず、止まるまで数秒以上かかったため)
        stableSteps = onRod && lifted && !LeftContact && !RightContact && !TableContact ? stableSteps + 1 : 0;
        var success = stableSteps >= Mathf.RoundToInt(SuccessHoldSeconds / DecisionSeconds);
        var failed = Mug.transform.position.y - transform.position.y < -0.05f;
        return (reward, success, failed);
    }

    static float Tanh(float x) => (float)System.Math.Tanh(x);
}

/// <summary>マグカップの Rigidbody に付けて、触れている相手を MugTask に知らせる。</summary>
[ExecuteAlways]   // エディタの確かめ(再生せずに物理を進める)でも当たりを受け取る
public class MugContacts : MonoBehaviour
{
    public MugTask Task;
    void OnCollisionEnter(Collision c) => Task.OnMugContact(c.collider);
    void OnCollisionStay(Collision c) => Task.OnMugContact(c.collider);
}
