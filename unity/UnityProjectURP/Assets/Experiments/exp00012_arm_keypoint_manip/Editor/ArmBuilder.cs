using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// <summary>
/// Robot/panda.json(make_robot.py が Franka の URDF から作ったもの)から、ArticulationBody の腕を組み立てる。
///
/// - リンクごとに GameObject を作り、親のリンクの下に関節の位置・向きで置く(関節の枠 = 角度 0 のときの子のリンクの枠)
/// - 回転の関節: anchor の x 軸を URDF の軸(Unity の座標)に向け、可動域・速度・力の上限は URDF の値。直動の関節(指)も同じ
/// - 慣性: 質量・重心・主軸の慣性と向きを URDF の値で入れる(自動の計算は切る)
/// - 見た目: 付属の .dae。当たり判定: .obj を凸の MeshCollider に、箱は BoxCollider に
///
/// 確かめ用(-executeMethod):
/// - ArmBuilder.CheckFk: Robot/fk_cases.json の関節の角度で腕を置き、手先の位置・向きを Robot/fk_unity.json に書く(Python の check_fk.py が URDF の順運動学と比べる)
/// - ArmBuilder.DumpMeshes: 見た目と当たり判定の頂点を、リンクの枠の座標で Robot/mesh_dump.json に書く(.dae の取り込みの軸の向きを Python で確かめる)
/// </summary>
public static class ArmBuilder
{
    public const string Dir = "Assets/Experiments/exp00012_arm_keypoint_manip";
    const string RobotDir = Dir + "/Robot";

    // URDF の角度の正の向きを、ArticulationBody の駆動の正の向きに直す符号(CheckFk で確かめた: -1 で URDF の順運動学と手先が 0.002 mm 以内で合う)
    public static float JointSignValue = -1f;
    // .dae の取り込みの軸の向きを、リンクの枠(Unity の座標)に合わせる回転(DumpMeshes で確かめた: 取り込んだ .dae は y 軸まわりに 90° ずれる)
    public static Quaternion VisualCorrection = Quaternion.Euler(0f, 90f, 0f);

    [Serializable] class Pose { public float[] pos; public float[] rot; }
    [Serializable] class Geom { public float[] pos; public float[] rot; public string type; public string mesh; public float[] size; }
    [Serializable] class Inertial { public float mass; public float[] com; public float[] inertia; public float[] inertia_rot; }
    [Serializable] class Joint { public string name; public string type; public float[] pos; public float[] rot; public float[] axis; public float lower; public float upper; public float velocity; public float effort; public string mimic; }
    [Serializable] class Body { public string name; public string parent; public Joint joint; public Inertial inertial; public Geom[] visual; public Geom[] collision; }
    [Serializable] class Tcp { public string parent; public float[] pos; public float[] rot; }
    [Serializable] class Robot { public Body[] bodies; public Tcp tcp; }

    static Vector3 V(float[] a) => new Vector3(a[0], a[1], a[2]);
    static Quaternion Q(float[] a) => new Quaternion(a[0], a[1], a[2], a[3]);

    /// <summary>腕を組み立てて、ArmController を付けた根元の GameObject を返す。</summary>
    public static ArmController Build(Transform parent, Material armMaterial = null)
    {
        var robot = JsonUtility.FromJson<Robot>(File.ReadAllText(RobotDir + "/panda.json"));
        var go = new Dictionary<string, GameObject>();
        var holder = new GameObject("Panda");
        holder.transform.SetParent(parent, false);
        var joints = new List<ArticulationBody>();
        var fingers = new List<ArticulationBody>();
        foreach (var b in robot.bodies)
        {
            var g = new GameObject(b.name);
            go[b.name] = g;
            if (b.parent == null || b.joint == null || string.IsNullOrEmpty(b.parent))
                g.transform.SetParent(holder.transform, false);
            else
            {
                g.transform.SetParent(go[b.parent].transform, false);
                g.transform.localPosition = V(b.joint.pos);
                g.transform.localRotation = Q(b.joint.rot);
            }
            var ab = g.AddComponent<ArticulationBody>();
            ab.automaticCenterOfMass = false;
            ab.automaticInertiaTensor = false;
            ab.mass = b.inertial.mass;
            ab.centerOfMass = V(b.inertial.com);
            ab.inertiaTensor = V(b.inertial.inertia);
            ab.inertiaTensorRotation = Q(b.inertial.inertia_rot);
            ab.linearDamping = 0f;
            ab.angularDamping = 0f;
            ab.jointFriction = 0f;
            ab.solverIterations = 32;          // 段 0 の確かめで決めた値(プロジェクト全体の既定は変えない)
            ab.solverVelocityIterations = 8;
            if (b.joint == null || string.IsNullOrEmpty(b.joint.type))
                ab.immovable = true;   // 根元(机に固定)
            else if (b.joint.type == "fixed")
                ab.jointType = ArticulationJointType.FixedJoint;
            else
            {
                var axis = V(b.joint.axis);
                ab.anchorPosition = Vector3.zero;
                ab.anchorRotation = Quaternion.FromToRotation(Vector3.right, axis);
                ab.matchAnchors = true;
                var d = ab.xDrive;
                d.forceLimit = b.joint.effort;
                d.driveType = ArticulationDriveType.Force;   // ばねと減衰の力(力の上限は URDF の effort)。Target は「ほぼ運動学的に追う」ので使わない
                if (b.joint.type == "revolute")
                {
                    ab.jointType = ArticulationJointType.RevoluteJoint;
                    ab.twistLock = ArticulationDofLock.LimitedMotion;
                    float lo = JointSignValue * b.joint.lower * Mathf.Rad2Deg, hi = JointSignValue * b.joint.upper * Mathf.Rad2Deg;
                    d.lowerLimit = Mathf.Min(lo, hi);
                    d.upperLimit = Mathf.Max(lo, hi);
                    ab.maxJointVelocity = b.joint.velocity;
                    joints.Add(ab);
                }
                else
                {
                    ab.jointType = ArticulationJointType.PrismaticJoint;
                    ab.linearLockX = ArticulationDofLock.LimitedMotion;
                    d.lowerLimit = b.joint.lower;
                    d.upperLimit = b.joint.upper;
                    ab.maxJointVelocity = b.joint.velocity;
                    fingers.Add(ab);
                }
                ab.xDrive = d;
            }
            foreach (var v in b.visual)
            {
                var asset = AssetDatabase.LoadAssetAtPath<GameObject>($"{RobotDir}/visual/{v.mesh}.dae");
                var inst = (GameObject)PrefabUtility.InstantiatePrefab(asset);
                PrefabUtility.UnpackPrefabInstance(inst, PrefabUnpackMode.Completely, InteractionMode.AutomatedAction);
                var holderV = new GameObject("Visual");
                holderV.transform.SetParent(g.transform, false);
                holderV.transform.localPosition = V(v.pos);
                holderV.transform.localRotation = Q(v.rot) * VisualCorrection;
                inst.transform.SetParent(holderV.transform, false);
                foreach (var c in inst.GetComponentsInChildren<Collider>()) UnityEngine.Object.DestroyImmediate(c);
                if (armMaterial != null)
                    foreach (var r in inst.GetComponentsInChildren<MeshRenderer>()) r.sharedMaterials = r.sharedMaterials.Select(_ => armMaterial).ToArray();
            }
            var k = 0;
            foreach (var c in b.collision)
            {
                var cg = new GameObject($"Collision{k++}");
                cg.transform.SetParent(g.transform, false);
                cg.transform.localPosition = V(c.pos);
                cg.transform.localRotation = Q(c.rot);
                if (c.type == "box")
                    cg.AddComponent<BoxCollider>().size = V(c.size);
                else
                {
                    var mesh = AssetDatabase.LoadAllAssetsAtPath($"{RobotDir}/collision/{c.mesh}.obj").OfType<Mesh>().First();
                    var mc = cg.AddComponent<MeshCollider>();
                    mc.sharedMesh = mesh;
                    mc.convex = true;
                }
            }
        }
        var tcp = new GameObject("Tcp").transform;
        tcp.SetParent(go[robot.tcp.parent].transform, false);
        tcp.localPosition = V(robot.tcp.pos);
        tcp.localRotation = Q(robot.tcp.rot);
        var arm = holder.AddComponent<ArmController>();
        arm.Root = go[robot.bodies[0].name].GetComponent<ArticulationBody>();
        arm.Joints = joints.ToArray();
        arm.Fingers = fingers.ToArray();
        arm.JointSign = Enumerable.Repeat(JointSignValue, joints.Count).ToArray();
        arm.Tcp = tcp;
        return arm;
    }

    [Serializable] class FkCases { public FkCase[] cases; }
    [Serializable] class FkCase { public float[] q; }
    [Serializable] class FkOut { public List<FkRow> rows = new List<FkRow>(); }
    [Serializable] class FkRow { public float[] tcp_pos; public float[] tcp_rot; public float[] q_read; }

    /// <summary>fk_cases.json の関節の角度で腕を置き、手先の位置・向きを書く(重力なし、物理を少し進めて姿勢を反映する)。</summary>
    public static void CheckFk()
    {
        var sign = Environment.GetCommandLineArgs().SkipWhile(a => a != "-jointSign").Skip(1).FirstOrDefault();
        if (sign != null) JointSignValue = float.Parse(sign);
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        Physics.simulationMode = SimulationMode.Script;
        Physics.gravity = Vector3.zero;
        var arm = Build(null);
        arm.IgnoreSelfCollisions();
        var cases = JsonUtility.FromJson<FkCases>(File.ReadAllText(RobotDir + "/fk_cases.json"));
        var outv = new FkOut();
        foreach (var c in cases.cases)
        {
            arm.Teleport(c.q, 0.04f);
            for (var s = 0; s < 3; s++) Physics.Simulate(0.001f);
            var p = arm.Tcp.position;
            var r = arm.Tcp.rotation;
            outv.rows.Add(new FkRow { tcp_pos = new[] { p.x, p.y, p.z }, tcp_rot = new[] { r.x, r.y, r.z, r.w },
                                      q_read = Enumerable.Range(0, arm.Joints.Length).Select(arm.JointAngle).ToArray() });
        }
        File.WriteAllText(RobotDir + "/fk_unity.json", JsonUtility.ToJson(outv));
        Debug.Log($"CheckFk: {outv.rows.Count} cases, sign {JointSignValue}");
    }

    [Serializable] class MeshDump { public List<LinkDump> links = new List<LinkDump>(); }
    [Serializable] class LinkDump { public string name; public List<float> visual = new List<float>(); public List<float> collision = new List<float>(); }

    /// <summary>見た目と当たり判定の頂点(リンクの枠の座標、最大 3000 点ずつ)を書く。</summary>
    public static void DumpMeshes()
    {
        EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        var arm = Build(null);
        var outv = new MeshDump();
        foreach (var ab in arm.GetComponentsInChildren<ArticulationBody>())
        {
            var t = ab.transform;
            var d = new LinkDump { name = t.name };
            foreach (Transform ch in t)
            {
                if (ch.name == "Visual")
                    foreach (var mf in ch.GetComponentsInChildren<MeshFilter>())
                        Add(d.visual, mf.sharedMesh.vertices.Select(v => t.InverseTransformPoint(mf.transform.TransformPoint(v))));
                var mc = ch.GetComponent<MeshCollider>();
                if (mc != null) Add(d.collision, mc.sharedMesh.vertices.Select(v => t.InverseTransformPoint(mc.transform.TransformPoint(v))));
            }
            outv.links.Add(d);
        }
        File.WriteAllText(RobotDir + "/mesh_dump.json", JsonUtility.ToJson(outv));
        Debug.Log("DumpMeshes: done");

        static void Add(List<float> dst, IEnumerable<Vector3> pts)
        {
            var arr = pts.ToArray();
            var step = Mathf.Max(1, arr.Length / 3000);
            for (var i = 0; i < arr.Length; i += step) { dst.Add(arr[i].x); dst.Add(arr[i].y); dst.Add(arr[i].z); }
        }
    }
}
