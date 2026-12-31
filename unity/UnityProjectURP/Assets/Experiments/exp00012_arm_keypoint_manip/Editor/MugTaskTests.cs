using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// <summary>
/// マグカップを掛ける課題が、物理の上で解けるかを、正解の位置を使う決まった手順で確かめる(-executeMethod MugTaskTests.Run)。
/// 方策の学習ではない(課題の作りと成功の判定の確かめ)。結果は Robot/mug_script.json に書く。
///
/// 手順: 取っ手と反対側の口の縁の上へ(指の閉じる向きを縁の半径の向きに合わせる)→ 降りる → 閉じる → 持ち上げる →
///   取っ手の輪の中心が棒の先の手前に来て、輪の面が棒と直交する姿勢へ → 棒に沿って 6 割の位置まで差し入れる → 2 cm 下げる → 開く → 上へ離れる → 2 秒待つ
/// </summary>
public static class MugTaskTests
{
    [Serializable] class Result { public List<Row> rows = new List<Row>(); }
    [Serializable] class Row { public int seed; public bool success; public bool grasped; public float lift_mm; public bool on_rod_before_release; public float final_reward; public float mug_y_mm; public string trace; }

    const float Dt = ArmTraining.PhysicsDt;

    public static void Run()
    {
        EditorSceneManager.OpenScene(ArmSceneBuilder.ScenePath);
        Physics.simulationMode = SimulationMode.Script;
        var agent = UnityEngine.Object.FindFirstObjectByType<ArmAgent>();
        var arm = agent.Arm;
        var task = agent.Task;
        arm.IgnoreSelfCollisions();
        var res = new Result();
        var n = int.Parse(Environment.GetCommandLineArgs().SkipWhile(a => a != "-seeds").Skip(1).FirstOrDefault() ?? "10");
        for (var seed = 0; seed < n; seed++) res.rows.Add(Episode(arm, task, seed));
        File.WriteAllText(ArmBuilder.Dir + "/Robot/mug_script.json", JsonUtility.ToJson(res, true));
        Debug.Log($"MugTaskTests: {res.rows.Count(r => r.success)} / {res.rows.Count} success");
    }

    static void Sim(ArmController arm, MugTask task, float seconds)
    {
        for (var i = 0; i < Mathf.RoundToInt(seconds / Dt); i++) { task.ClearContacts(); arm.Step(Dt); Physics.Simulate(Dt); }
    }

    static void Go(ArmController arm, MugTask task, Vector3 pos, Quaternion rot, float seconds)
    {
        arm.SetTcpTarget(pos, rot);
        Sim(arm, task, seconds);
    }

    static Row Episode(ArmController arm, MugTask task, int seed)
    {
        var row = new Row { seed = seed };
        arm.Teleport(ArmAgent.Ready, 0.08f);
        task.Generate(seed);
        Physics.Simulate(1e-4f);
        Sim(arm, task, 0.3f);
        var (radius, height, wall) = task.MugSize;
        var mug = task.Mug.transform;
        // 掴む点: 取っ手と反対側(マグカップの -x)の縁、口から 1.5 cm 下。指の閉じる向き(手の x)を、マグカップの x に合わせる
        var grasp = mug.TransformPoint(new Vector3(-(radius - wall / 2), height - 0.015f, 0f));
        var r0 = arm.Tcp.rotation;
        var handX = Vector3.ProjectOnPlane(r0 * Vector3.right, Vector3.up);
        var mugX = Vector3.ProjectOnPlane(mug.right, Vector3.up);
        if (Vector3.Dot(handX, mugX) < 0) mugX = -mugX;
        var down = Quaternion.FromToRotation(handX, mugX) * r0;
        Go(arm, task, grasp + Vector3.up * 0.12f, down, 1.5f);
        Go(arm, task, grasp, down, 1.0f);
        arm.SetGripper(0f);
        Sim(arm, task, 0.6f);
        row.grasped = task.LeftContact && task.RightContact;
        var y0 = mug.position.y;
        Go(arm, task, arm.Tcp.position + Vector3.up * 0.25f, down, 1.5f);
        row.lift_mm = (mug.position.y - y0) * 1000f;
        // マグカップの、手先から見た姿勢(掴んだあとは動かない)
        var mugInTcpPos = Quaternion.Inverse(arm.Tcp.rotation) * (mug.position - arm.Tcp.position);
        var mugInTcpRot = Quaternion.Inverse(arm.Tcp.rotation) * mug.rotation;
        // 望むマグカップの姿勢: 縦の軸まわりの回転だけで、マグカップの z(輪の面の法線)を棒の水平の向きに合わせる(符号は今に近い方)
        var (dir, length) = task.Rod;
        var rodH = Vector3.ProjectOnPlane(dir, Vector3.up).normalized;
        var mz = Vector3.ProjectOnPlane(mug.forward, Vector3.up).normalized;
        var wantZ = Vector3.Dot(mz, rodH) >= 0 ? rodH : -rodH;
        var mugRot = Quaternion.FromToRotation(mz, wantZ) * mug.rotation;
        var openingInMug = Quaternion.Inverse(mug.rotation) * (task.MugOpening - mug.position);
        // 輪の中心を点 p に置くときの手先の目標
        (Vector3, Quaternion) TcpFor(Vector3 p)
        {
            var mugPos = p - mugRot * openingInMug;
            var tcpRot = mugRot * Quaternion.Inverse(mugInTcpRot);
            return (mugPos - tcpRot * mugInTcpPos, tcpRot);
        }
        var root = task.RodRoot;
        var outside = root + dir * (length + 0.06f);
        var (p1, q1) = TcpFor(outside + Vector3.up * 0.04f);
        Go(arm, task, p1, q1, 2.0f);
        var (p2, q2) = TcpFor(outside);
        Go(arm, task, p2, q2, 1.0f);
        var (p3, q3) = TcpFor(root + dir * (0.6f * length));
        Go(arm, task, p3, q3, 2.0f);
        var (p4, q4) = TcpFor(root + dir * (0.6f * length) + Vector3.down * 0.02f);
        Go(arm, task, p4, q4, 1.0f);
        var (_, ok, _) = task.Evaluate(arm.Tcp.position);
        var rel = task.MugOpening - root;
        var s = Vector3.Dot(rel, dir);
        row.on_rod_before_release = s > 0.15f * length && s < length && (rel - s * dir).magnitude < 0.045f;
        arm.SetGripper(0.08f);
        Sim(arm, task, 0.5f);
        Go(arm, task, arm.Tcp.position - wantZ * 0.0f + Vector3.up * 0.10f, arm.Tcp.rotation, 1.0f);
        // 2 秒待つ(判断 0.1 秒ごとに判定)
        for (var k = 0; k < 30 && !row.success; k++)
        {
            Sim(arm, task, 0.1f);
            var (reward, success, _) = task.Evaluate(arm.Tcp.position);
            row.success |= success;
            row.final_reward = reward;
            row.trace += $"{task.Mug.linearVelocity.magnitude:F3}{(task.LeftContact || task.RightContact ? "F" : "")}{(task.TableContact ? "T" : "")} ";
        }
        row.mug_y_mm = (mug.position.y - task.transform.position.y) * 1000f;
        return row;
    }
}
