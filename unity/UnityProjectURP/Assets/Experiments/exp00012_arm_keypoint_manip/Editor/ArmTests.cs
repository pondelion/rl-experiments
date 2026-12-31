using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// <summary>
/// 腕の物理の確かめ(-executeMethod ArmTests.Run)。重力あり、物理は手で刻む。結果は Robot/arm_tests.json に書く。
///
/// - 逆運動学の追従: 用意の姿勢から、作業の範囲の中のランダムな手先の目標(向きは下向きのまま)へ 2 秒追わせ、位置・向きのずれを測る
/// - 掴み: 机の上の箱(幅 dims、質量 mass)を、上から降りて指で挟み(摩擦だけ)、0.2 m 持ち上げて 2 秒保つ。箱が手先からどれだけずれたかを測る
/// 物理の刻み(dt)と、ソルバーの反復の回数を変えて比べる。
/// </summary>
public static class ArmTests
{
    // Franka の「用意」の姿勢(franka_ros の ready の関節の角度) [rad]
    public static readonly float[] Ready = { 0f, -0.785f, 0f, -2.356f, 0f, 1.571f, 0.785f };

    [Serializable] class Result { public List<Row> rows = new List<Row>(); }
    [Serializable] class Row
    {
        public float dt; public int iters; public string test; public float size; public float mass; public float friction;
        public float descend_err_mm; public float box_moved_mm; public float pos_err_mm; public float rot_err_deg; public float slip_mm; public float lift_mm; public float width_mm; public float ms_per_step;
    }

    /// <summary>ヤコビアンの列を、関節を少し回したときの手先の動き(差分)と比べる(重力なし)。</summary>
    public static void JacobianCheck()
    {
        var arm = Setup(0.002f, 32);
        Physics.gravity = Vector3.zero;
        var lines = new List<string>();
        const float d = 1e-3f;
        foreach (var q0 in new[] { Ready, new[] { 0.5f, -0.3f, 0.4f, -1.8f, 0.6f, 2.0f, -0.5f } })
        {
            arm.Teleport(q0, 0.04f); Physics.Simulate(1e-4f);
            var J = arm.Jacobian();
            var p0 = arm.Tcp.position;
            for (var i = 0; i < 7; i++)
            {
                var q1 = (float[])q0.Clone(); q1[i] += d;
                arm.Teleport(q1, 0.04f); Physics.Simulate(1e-4f);
                var fd = (arm.Tcp.position - p0) / d;
                lines.Add($"joint {i + 1}: J {J[0, i]:F4} {J[1, i]:F4} {J[2, i]:F4}  diff {fd.x:F4} {fd.y:F4} {fd.z:F4}");
            }
        }
        File.WriteAllLines(ArmBuilder.Dir + "/Robot/jacobian_check.txt", lines);
    }

    /// <summary>掴みの確かめの途中の、手先・指・箱の位置を 0.1 秒ごとに書く(dt と摩擦は引数)。</summary>
    public static void GraspTrace()
    {
        var args = Environment.GetCommandLineArgs();
        string Arg(string k, string d) => args.SkipWhile(a => a != k).Skip(1).FirstOrDefault() ?? d;
        var dt = float.Parse(Arg("-dt", "0.002"));
        var arm = Setup(dt, 32);
        var lines = new List<string>();
        var t = 0f;
        Sim(arm, dt, 0.3f);
        var rot = arm.Tcp.rotation;
        foreach (var y in new[] { 0.25f, 0.05f })
        {
            arm.SetTcpTarget(new Vector3(0f, y, 0.5f), rot);
            for (var k = 0; k < 20; k++)
            {
                Sim(arm, dt, 0.1f); t += 0.1f;
                var q = string.Join(" ", Enumerable.Range(0, 7).Select(i => arm.JointAngle(i).ToString("F3")));
                lines.Add($"t {t:F1} target_y {y} tcp {arm.Tcp.position.x:F3} {arm.Tcp.position.y:F3} {arm.Tcp.position.z:F3} width {arm.FingerWidth:F4} q {q}");
            }
        }
        File.WriteAllLines(ArmBuilder.Dir + "/Robot/grasp_trace.txt", lines);
    }

    public static void Run()
    {
        var res = new Result();
        foreach (var dt in new[] { 0.002f, 0.005f })
        foreach (var it in new[] { 32 })
        {
            res.rows.AddRange(IkTest(dt, it));
            foreach (var size in new[] { 0.03f, 0.05f })
            foreach (var mass in new[] { 0.1f, 0.5f })
                res.rows.Add(GraspTest(dt, it, size, mass, 1.0f));
            res.rows.Add(GraspTest(dt, it, 0.05f, 0.5f, 0.5f));
        }
        File.WriteAllText(ArmBuilder.Dir + "/Robot/arm_tests.json", JsonUtility.ToJson(res, true));
        Debug.Log("ArmTests: done");
    }

    static ArmController Setup(float dt, int iters)
    {
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        Physics.simulationMode = SimulationMode.Script;
        Physics.gravity = new Vector3(0f, -9.81f, 0f);
        Physics.defaultSolverIterations = iters;
        Physics.defaultSolverVelocityIterations = Mathf.Max(1, iters / 4);
        Time.fixedDeltaTime = dt;
        var arm = ArmBuilder.Build(null);
        foreach (var ab in arm.GetComponentsInChildren<ArticulationBody>()) { ab.solverIterations = iters; ab.solverVelocityIterations = Mathf.Max(1, iters / 4); }
        arm.IgnoreSelfCollisions();
        arm.Teleport(Ready, 0.08f);
        return arm;
    }

    static void Sim(ArmController arm, float dt, float seconds)
    {
        var n = Mathf.RoundToInt(seconds / dt);
        for (var i = 0; i < n; i++) { arm.Step(dt); Physics.Simulate(dt); }
    }

    static List<Row> IkTest(float dt, int iters)
    {
        var rows = new List<Row>();
        var arm = Setup(dt, iters);
        Sim(arm, dt, 0.5f);
        var rot = arm.Tcp.rotation;
        var rng = new System.Random(0);
        float R(float a, float b) => a + (float)rng.NextDouble() * (b - a);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var steps = 0;
        float maxPos = 0f, maxRot = 0f, sumPos = 0f;
        const int N = 10;
        for (var k = 0; k < N; k++)
        {
            var target = new Vector3(R(-0.3f, 0.3f), R(0.05f, 0.5f), R(0.35f, 0.65f));   // 根元の前の机の上(Unity の z が前、y が上)
            arm.SetTcpTarget(target, rot);
            Sim(arm, dt, 2f);
            steps += Mathf.RoundToInt(2f / dt);
            var pe = (arm.Tcp.position - target).magnitude * 1000f;
            var re = Quaternion.Angle(arm.Tcp.rotation, rot);
            maxPos = Mathf.Max(maxPos, pe); maxRot = Mathf.Max(maxRot, re); sumPos += pe;
        }
        rows.Add(new Row { dt = dt, iters = iters, test = "ik_max", pos_err_mm = maxPos, rot_err_deg = maxRot, ms_per_step = (float)sw.Elapsed.TotalMilliseconds / steps });
        rows.Add(new Row { dt = dt, iters = iters, test = "ik_mean", pos_err_mm = sumPos / N });
        return rows;
    }

    static Row GraspTest(float dt, int iters, float size, float mass, float friction)
    {
        var arm = Setup(dt, iters);
        var mat = new PhysicsMaterial { staticFriction = friction, dynamicFriction = friction, frictionCombine = PhysicsMaterialCombine.Average };
        foreach (var f in arm.Fingers) foreach (var c in f.GetComponentsInChildren<Collider>()) c.sharedMaterial = mat;
        var table = GameObject.CreatePrimitive(PrimitiveType.Cube);
        table.transform.position = new Vector3(0f, -0.025f, 0.5f);
        table.transform.localScale = new Vector3(1f, 0.05f, 0.8f);
        table.GetComponent<Collider>().sharedMaterial = mat;
        var box = GameObject.CreatePrimitive(PrimitiveType.Cube);
        box.transform.localScale = new Vector3(size, 0.08f, size);
        box.transform.position = new Vector3(0f, 0.04f, 0.5f);
        box.GetComponent<Collider>().sharedMaterial = mat;
        var rb = box.AddComponent<Rigidbody>();
        rb.mass = mass;
        rb.collisionDetectionMode = CollisionDetectionMode.Continuous;
        rb.solverIterations = iters;
        Sim(arm, dt, 0.3f);
        var rot = arm.Tcp.rotation;
        // 上から降りる → 挟む → 持ち上げる → 保つ
        arm.SetTcpTarget(new Vector3(0f, 0.25f, 0.5f), rot); Sim(arm, dt, 2f);
        var boxStart = box.transform.position;
        arm.SetTcpTarget(new Vector3(0f, 0.05f, 0.5f), rot); Sim(arm, dt, 2f);
        var descendErr = (arm.Tcp.position - new Vector3(0f, 0.05f, 0.5f)).magnitude * 1000f;
        var boxMoved = (box.transform.position - boxStart).magnitude * 1000f;
        arm.SetGripper(0f); Sim(arm, dt, 1f);
        var rel0 = arm.Tcp.InverseTransformPoint(box.transform.position);
        var y0 = box.transform.position.y;
        arm.SetTcpTarget(new Vector3(0f, 0.25f, 0.5f), rot); Sim(arm, dt, 2f);
        Sim(arm, dt, 2f);
        var rel1 = arm.Tcp.InverseTransformPoint(box.transform.position);
        return new Row { dt = dt, iters = iters, test = "grasp", size = size, mass = mass, friction = friction,
                         descend_err_mm = descendErr, box_moved_mm = boxMoved, slip_mm = (rel1 - rel0).magnitude * 1000f, lift_mm = (box.transform.position.y - y0) * 1000f, width_mm = arm.FingerWidth * 1000f };
    }
}
