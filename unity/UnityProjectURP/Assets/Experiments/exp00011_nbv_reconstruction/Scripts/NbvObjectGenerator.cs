using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// exp00011: 撮る対象の物(遺跡・彫像のような形)を seed から手続き的に作る。
///
/// 物は、台座・柱と梁(下をくぐれるアーチ)・凸凹の塊(ノイズで膨らませた球)・輪・円錐などの部品を 3〜8 個組み合わせる。
/// 張り出し・くぼみ・穴ができるので、どの向きから撮るかで見える面が大きく変わる。大きさは、原点を中心とする半径 0.5 m ほどの
/// 範囲に収まり、床(y = 0)の上に立つ。部品ごとに色とノイズの模様(深度の推定の手がかりになる)を変える。
/// 照明(太陽の向き・強さ、空の色)と床の色も seed で変える。
/// </summary>
public class NbvObjectGenerator : MonoBehaviour
{
    public Light Sun;
    public Renderer Floor;
    public Shader LitShader;

    /// <summary>今の物の部品の Renderer(正解の描画で番号 1 を付ける)。</summary>
    public readonly List<Renderer> Parts = new List<Renderer>();
    public int CurrentSeed { get; private set; } = int.MinValue;

    readonly List<Object> owned = new List<Object>();  // 作った材質・テクスチャ・メッシュ(作り直すときに消す)
    GameObject root;
    Material floorMat;

    static float Range(System.Random r, float a, float b) => a + (float)r.NextDouble() * (b - a);

    /// <summary>seed の物を作る(同じ seed なら作り直さない)。</summary>
    public void Generate(int seed)
    {
        if (seed == CurrentSeed) return;
        CurrentSeed = seed;
        if (root != null) Destroy(root);
        foreach (var o in owned) Destroy(o);
        owned.Clear();
        Parts.Clear();
        root = new GameObject("Object");
        var rng = new System.Random(seed);
        var palette = new Material[3];
        for (var i = 0; i < palette.Length; i++) palette[i] = RandomMaterial(rng);

        var n = rng.Next(3, 9);
        // 台座(半分の確率)
        if (rng.NextDouble() < 0.5)
            AddPrimitive(PrimitiveType.Cube, new Vector3(0, 0.05f, 0), new Vector3(Range(rng, 0.5f, 0.9f), 0.1f, Range(rng, 0.5f, 0.9f)),
                Quaternion.Euler(0, Range(rng, 0, 90), 0), palette[0]);
        for (var k = 0; k < n; k++)
        {
            var mat = palette[rng.Next(palette.Length)];
            var p = new Vector3(Range(rng, -0.3f, 0.3f), 0f, Range(rng, -0.3f, 0.3f));
            var yaw = Quaternion.Euler(0, Range(rng, 0, 360), 0);
            switch (rng.Next(6))
            {
                case 0: // 柱 2 本と梁(アーチ。下をくぐれる)
                {
                    var h = Range(rng, 0.35f, 0.8f);
                    var w = Range(rng, 0.25f, 0.5f);
                    var r = Range(rng, 0.03f, 0.07f);
                    var ax = yaw * Vector3.right;
                    foreach (var s in new[] { -1f, 1f })
                        AddPrimitive(PrimitiveType.Cylinder, p + ax * (s * w / 2) + Vector3.up * h / 2, new Vector3(2 * r, h / 2, 2 * r), yaw, mat);
                    AddPrimitive(PrimitiveType.Cube, p + Vector3.up * (h + 0.03f), new Vector3(w + 4 * r, 0.06f, 3 * r), yaw, mat);
                    break;
                }
                case 1: // 凸凹の塊
                {
                    var r = Range(rng, 0.12f, 0.28f);
                    AddMesh(BlobMesh(rng), p + Vector3.up * Range(rng, r * 0.7f, 0.6f), Vector3.one * r, yaw, mat);
                    break;
                }
                case 2: // 立てた輪(穴が開く)
                {
                    var R = Range(rng, 0.12f, 0.25f);
                    AddMesh(TorusMesh(R, Range(rng, 0.025f, 0.06f)), p + Vector3.up * (R + 0.05f), Vector3.one, yaw * Quaternion.Euler(90, 0, 0), mat);
                    break;
                }
                case 3: // 斜めの箱(張り出し)
                {
                    var s = new Vector3(Range(rng, 0.08f, 0.4f), Range(rng, 0.08f, 0.4f), Range(rng, 0.08f, 0.4f));
                    AddPrimitive(PrimitiveType.Cube, p + Vector3.up * Range(rng, 0.1f, 0.6f), s,
                        Quaternion.Euler(Range(rng, -40, 40), Range(rng, 0, 360), Range(rng, -40, 40)), mat);
                    break;
                }
                case 4: // 円錐
                {
                    var h = Range(rng, 0.2f, 0.6f);
                    AddMesh(ConeMesh(), p + Vector3.up * h / 2, new Vector3(Range(rng, 0.1f, 0.25f), h, Range(rng, 0.1f, 0.25f)), yaw, mat);
                    break;
                }
                default: // 横に寝かせた円柱
                {
                    var l = Range(rng, 0.2f, 0.6f);
                    var r = Range(rng, 0.04f, 0.12f);
                    AddPrimitive(PrimitiveType.Cylinder, p + Vector3.up * Range(rng, r, 0.6f), new Vector3(2 * r, l / 2, 2 * r),
                        yaw * Quaternion.Euler(90, 0, 0), mat);
                    break;
                }
            }
        }

        // 照明と床。
        Sun.transform.rotation = Quaternion.Euler(Range(rng, 25, 75), Range(rng, 0, 360), 0);
        Sun.intensity = Range(rng, 0.8f, 2.0f);
        if (floorMat == null) floorMat = Floor.material;  // 複製(アセットは変えない)
        floorMat.SetColor("_BaseColor", Color.HSVToRGB(Range(rng, 0, 1), Range(rng, 0, 0.3f), Range(rng, 0.3f, 0.8f)));
    }

    Material RandomMaterial(System.Random rng)
    {
        var m = new Material(LitShader);
        var baseCol = Color.HSVToRGB(Range(rng, 0, 1), Range(rng, 0.1f, 0.7f), Range(rng, 0.35f, 0.9f));
        m.SetColor("_BaseColor", Color.white);
        m.SetFloat("_Smoothness", Range(rng, 0.05f, 0.5f));
        m.SetFloat("_Cull", 0f);  // 両面を描く(斜めに置いた部品の内側が見えても穴にならない)
        // ノイズの模様(石のような斑)
        const int size = 64;
        var tex = new Texture2D(size, size, TextureFormat.RGB24, true) { wrapMode = TextureWrapMode.Repeat };
        var scale = Range(rng, 2f, 10f);
        var ox = Range(rng, 0, 100);
        var oy = Range(rng, 0, 100);
        var contrast = Range(rng, 0.1f, 0.5f);
        var px = new Color[size * size];
        for (var y = 0; y < size; y++)
        for (var x = 0; x < size; x++)
        {
            var v = Mathf.PerlinNoise(ox + x * scale / size, oy + y * scale / size) - 0.5f;
            v += 0.5f * (Mathf.PerlinNoise(ox + 50 + x * scale * 3 / size, oy + y * scale * 3 / size) - 0.5f);
            px[y * size + x] = baseCol * (1f + contrast * 2f * v);
        }
        tex.SetPixels(px);
        tex.Apply();
        m.SetTexture("_BaseMap", tex);
        m.SetTextureScale("_BaseMap", Vector2.one * Range(rng, 1f, 3f));
        owned.Add(m);
        owned.Add(tex);
        return m;
    }

    void AddPrimitive(PrimitiveType type, Vector3 pos, Vector3 scale, Quaternion rot, Material mat)
    {
        var go = GameObject.CreatePrimitive(type);
        Destroy(go.GetComponent<Collider>());
        Place(go, pos, scale, rot, mat);
    }

    void AddMesh(Mesh mesh, Vector3 pos, Vector3 scale, Quaternion rot, Material mat)
    {
        owned.Add(mesh);
        var go = new GameObject("Part");
        go.AddComponent<MeshFilter>().sharedMesh = mesh;
        go.AddComponent<MeshRenderer>();
        Place(go, pos, scale, rot, mat);
    }

    void Place(GameObject go, Vector3 pos, Vector3 scale, Quaternion rot, Material mat)
    {
        go.transform.SetParent(root.transform, false);
        go.transform.SetPositionAndRotation(pos, rot);
        go.transform.localScale = scale;
        var r = go.GetComponent<Renderer>();
        r.sharedMaterial = mat;
        Parts.Add(r);
    }

    /// <summary>ノイズで膨らませた単位球(半径 1 前後)。</summary>
    static Mesh BlobMesh(System.Random rng)
    {
        const int lat = 24, lon = 32;
        var o = new Vector3(Range(rng, 0, 50), Range(rng, 0, 50), Range(rng, 0, 50));
        var freq = Range(rng, 1.5f, 3.5f);
        var amp = Range(rng, 0.15f, 0.45f);
        var verts = new List<Vector3>();
        for (var i = 0; i <= lat; i++)
        for (var j = 0; j <= lon; j++)
        {
            var th = Mathf.PI * i / lat;
            var ph = 2 * Mathf.PI * j / lon;
            var d = new Vector3(Mathf.Sin(th) * Mathf.Cos(ph), Mathf.Cos(th), Mathf.Sin(th) * Mathf.Sin(ph));
            var q = d * freq + o;
            var n = Mathf.PerlinNoise(q.x, q.y + q.z * 0.7f) - 0.5f;
            verts.Add(d * (1f + amp * 2f * n));
        }
        return Grid(verts, lat, lon);
    }

    /// <summary>xz 平面に寝た輪(中心の半径 R、管の半径 r)。</summary>
    static Mesh TorusMesh(float R, float r)
    {
        const int seg = 32, side = 12;
        var verts = new List<Vector3>();
        for (var i = 0; i <= seg; i++)
        for (var j = 0; j <= side; j++)
        {
            var u = 2 * Mathf.PI * i / seg;
            var v = 2 * Mathf.PI * j / side;
            verts.Add(new Vector3((R + r * Mathf.Cos(v)) * Mathf.Cos(u), r * Mathf.Sin(v), (R + r * Mathf.Cos(v)) * Mathf.Sin(u)));
        }
        return Grid(verts, seg, side);
    }

    /// <summary>底面の半径 0.5・高さ 1 の円錐(中心が原点)。</summary>
    static Mesh ConeMesh()
    {
        const int seg = 24, rows = 4;
        var verts = new List<Vector3>();
        for (var i = 0; i <= rows; i++)
        for (var j = 0; j <= seg; j++)
        {
            var t = (float)i / rows;  // 0 = 底、1 = 先端
            var a = 2 * Mathf.PI * j / seg;
            verts.Add(new Vector3(0.5f * (1 - t) * Mathf.Cos(a), t - 0.5f, 0.5f * (1 - t) * Mathf.Sin(a)));
        }
        return Grid(verts, rows, seg, true);
    }

    /// <summary>(a + 1) × (b + 1) の格子の頂点を三角形でつなぐ。flip は面の向き(法線)を外向きにそろえるための裏返し。</summary>
    static Mesh Grid(List<Vector3> verts, int a, int b, bool flip = false)
    {
        var tris = new List<int>();
        for (var i = 0; i < a; i++)
        for (var j = 0; j < b; j++)
        {
            int v0 = i * (b + 1) + j, v1 = v0 + 1, v2 = v0 + b + 1, v3 = v2 + 1;
            tris.AddRange(flip ? new[] { v0, v2, v1, v1, v2, v3 } : new[] { v0, v1, v2, v1, v3, v2 });
        }
        var mesh = new Mesh();
        mesh.SetVertices(verts);
        mesh.SetTriangles(tris, 0);
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();
        return mesh;
    }
}
