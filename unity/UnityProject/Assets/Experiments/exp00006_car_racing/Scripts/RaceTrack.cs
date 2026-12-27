using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// 周回コース 1 つ。コースの番号(乱数の種)から形を決め、道路・壁・地面のメッシュを作る。
///
/// 形の作り方: 円の周りに 10 個の点を、角度を少しずらし、中心からの距離を 45〜85 m のランダムにして置く。
/// それを Catmull-Rom の曲線で閉じた輪につなぎ、約 1 m ごとの点の列(中心線)にする。
/// 曲がりがきつすぎる(曲率半径 9 m 未満)か、コースの離れた部分どうしが近すぎる(道幅 + 6 m 未満)形は、
/// 同じ番号から決まる別の乱数でやり直す(番号が同じなら必ず同じ形になる)。
///
/// 中心線は、報酬(中心線に沿って進んだ距離)と 1 周の判定にだけ使い、方策の観測には入れない。
/// </summary>
public class RaceTrack : MonoBehaviour
{
    public const float Width = 10f, WallHeight = 1.2f, WallThickness = 1f;
    const int ControlPoints = 10;
    const float MinRadius = 45f, MaxRadius = 85f, MinCurvatureRadius = 9f, Spacing = 1f;

    public Material RoadMaterial, WallMaterial, GroundMaterial;

    /// <summary>コースごとに道路・壁・地面の色をランダムに変えるか(カメラの条件の見た目の汎化用)。</summary>
    public bool RandomizeColors;

    public int Seed { get; private set; } = -1;

    /// <summary>中心線の点(このコースの GameObject の座標、y = 0)と、そこまでの中心線の長さ。</summary>
    public readonly List<Vector3> Center = new List<Vector3>();
    readonly List<float> cumulative = new List<float>();
    public float Length { get; private set; }

    MeshFilter roadFilter, wallFilter, groundFilter;
    MeshCollider wallCollider;
    MeshRenderer roadRenderer, wallRenderer, groundRenderer;
    Material roadInstance, wallInstance, groundInstance;

    void EnsureObjects()
    {
        if (roadFilter != null) return;
        roadFilter = MakePart("Road", RoadMaterial, out roadRenderer);
        wallFilter = MakePart("Walls", WallMaterial, out wallRenderer);
        wallCollider = wallFilter.gameObject.AddComponent<MeshCollider>();
        groundFilter = MakePart("Ground", GroundMaterial, out groundRenderer);
        roadInstance = roadRenderer.material;
        wallInstance = wallRenderer.material;
        groundInstance = groundRenderer.material;
    }

    MeshFilter MakePart(string name, Material material, out MeshRenderer renderer)
    {
        var obj = new GameObject(name);
        obj.transform.SetParent(transform, false);
        renderer = obj.AddComponent<MeshRenderer>();
        renderer.sharedMaterial = material;
        return obj.AddComponent<MeshFilter>();
    }

    /// <summary>番号 seed のコースを作る(今と同じ番号なら何もしない)。</summary>
    public void Build(int seed)
    {
        if (seed == Seed) return;
        EnsureObjects();
        Seed = seed;
        for (var attempt = 0; ; attempt++)
        {
            var rng = new System.Random(seed * 31 + attempt);
            if (MakeCenterline(rng)) break;
        }
        BuildMeshes();
        if (RandomizeColors) ApplyColors(new System.Random(seed ^ 0x5bd1e995));
    }

    bool MakeCenterline(System.Random rng)
    {
        var points = new Vector3[ControlPoints];
        for (var i = 0; i < ControlPoints; i++)
        {
            var angle = (i + (float)(rng.NextDouble() - 0.5) * 0.5f) / ControlPoints * Mathf.PI * 2f;
            var radius = MinRadius + (float)rng.NextDouble() * (MaxRadius - MinRadius);
            points[i] = new Vector3(Mathf.Cos(angle), 0, Mathf.Sin(angle)) * radius;
        }
        // 細かく曲線の点を取り、約 Spacing m ごとに間引く
        var dense = new List<Vector3>();
        for (var i = 0; i < ControlPoints; i++)
        {
            var p0 = points[(i - 1 + ControlPoints) % ControlPoints];
            var p1 = points[i];
            var p2 = points[(i + 1) % ControlPoints];
            var p3 = points[(i + 2) % ControlPoints];
            for (var k = 0; k < 100; k++) dense.Add(CatmullRom(p0, p1, p2, p3, k / 100f));
        }
        Center.Clear();
        Center.Add(dense[0]);
        var acc = 0f;
        for (var i = 1; i < dense.Count; i++)
        {
            acc += Vector3.Distance(dense[i - 1], dense[i]);
            if (acc >= Spacing)
            {
                Center.Add(dense[i]);
                acc = 0f;
            }
        }
        var n = Center.Count;
        // 曲がりのきつさ: 前後 3 点で作る円の半径
        for (var i = 0; i < n; i++)
        {
            var a = Center[(i - 3 + n) % n];
            var b = Center[i];
            var c = Center[(i + 3) % n];
            if (CircumRadius(a, b, c) < MinCurvatureRadius) return false;
        }
        // 離れた部分どうしの近さ(中心線に沿って 40 m 以上離れた点どうし)
        for (var i = 0; i < n; i += 2)
        for (var j = i + 40; j < n; j += 2)
        {
            if (n - (j - i) < 40) continue;
            if (Vector3.Distance(Center[i], Center[j]) < Width + 6f) return false;
        }
        cumulative.Clear();
        var length = 0f;
        for (var i = 0; i < n; i++)
        {
            cumulative.Add(length);
            length += Vector3.Distance(Center[i], Center[(i + 1) % n]);
        }
        Length = length;
        return true;
    }

    static Vector3 CatmullRom(Vector3 p0, Vector3 p1, Vector3 p2, Vector3 p3, float t)
    {
        var t2 = t * t;
        var t3 = t2 * t;
        return 0.5f * (2f * p1 + (-p0 + p2) * t + (2f * p0 - 5f * p1 + 4f * p2 - p3) * t2 + (-p0 + 3f * p1 - 3f * p2 + p3) * t3);
    }

    static float CircumRadius(Vector3 a, Vector3 b, Vector3 c)
    {
        var ab = Vector3.Distance(a, b);
        var bc = Vector3.Distance(b, c);
        var ca = Vector3.Distance(c, a);
        var cross = Mathf.Abs((b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x));
        return cross < 1e-6f ? float.PositiveInfinity : ab * bc * ca / (2f * cross);
    }

    /// <summary>中心線の点 i での、進む向き(水平の単位ベクトル)。</summary>
    public Vector3 Tangent(int i)
    {
        var n = Center.Count;
        return (Center[(i + 1) % n] - Center[(i - 1 + n) % n]).normalized;
    }

    void BuildMeshes()
    {
        // 前のコースのメッシュを捨てる(捨てないと、コースを作り直すたびにメモリが増え続ける)
        wallCollider.sharedMesh = null;
        foreach (var filter in new[] { roadFilter, wallFilter, groundFilter })
        {
            if (filter.sharedMesh != null) Destroy(filter.sharedMesh);
            filter.sharedMesh = null;
        }
        var n = Center.Count;
        var half = Width * 0.5f;
        var left = new Vector3[n];
        var right = new Vector3[n];
        for (var i = 0; i < n; i++)
        {
            var normal = Vector3.Cross(Vector3.up, Tangent(i));  // 進む向きの左
            left[i] = Center[i] + normal * half;
            right[i] = Center[i] - normal * half;
        }

        // 道路: 左右の縁をつなぐ帯
        var roadVerts = new List<Vector3>();
        var roadTris = new List<int>();
        for (var i = 0; i < n; i++)
        {
            roadVerts.Add(left[i] + Vector3.up * 0.01f);
            roadVerts.Add(right[i] + Vector3.up * 0.01f);
        }
        for (var i = 0; i < n; i++)
        {
            int a = 2 * i, b = 2 * i + 1, c = 2 * ((i + 1) % n), d = 2 * ((i + 1) % n) + 1;
            roadTris.AddRange(new[] { a, c, b, b, c, d });
        }
        roadFilter.sharedMesh = MakeMesh(roadVerts, roadTris);

        // 壁: 左右の縁に、厚みのある箱を連ねる(内側・外側・上の面)
        var wallVerts = new List<Vector3>();
        var wallTris = new List<int>();
        AddWall(left, wallVerts, wallTris, +1);
        AddWall(right, wallVerts, wallTris, -1);
        var wallMesh = MakeMesh(wallVerts, wallTris);
        wallFilter.sharedMesh = wallMesh;
        wallCollider.sharedMesh = null;
        wallCollider.sharedMesh = wallMesh;

        // 地面: コース全体を覆う四角
        var size = MaxRadius + 40f;
        groundFilter.sharedMesh = MakeMesh(
            new List<Vector3> { new Vector3(-size, 0, -size), new Vector3(-size, 0, size), new Vector3(size, 0, size), new Vector3(size, 0, -size) },
            new List<int> { 0, 1, 2, 0, 2, 3 });
    }

    /// <summary>縁の点の列 edge に沿った壁を足す。side = +1 は左の壁(外へ厚みを出す)、-1 は右の壁。</summary>
    void AddWall(Vector3[] edge, List<Vector3> verts, List<int> tris, int side)
    {
        var n = edge.Length;
        var start = verts.Count;
        for (var i = 0; i < n; i++)
        {
            var outward = Vector3.Cross(Vector3.up, Tangent(i)) * side;
            var inner = edge[i];
            var outer = edge[i] + outward * WallThickness;
            verts.Add(inner);
            verts.Add(inner + Vector3.up * WallHeight);
            verts.Add(outer + Vector3.up * WallHeight);
            verts.Add(outer);
        }
        for (var i = 0; i < n; i++)
        {
            var a = start + 4 * i;
            var b = start + 4 * ((i + 1) % n);
            // 面 0-1(内側)、1-2(上)、2-3(外側)。両面から見えるように表と裏を両方入れる
            for (var k = 0; k < 3; k++)
            {
                int p = a + k, q = a + k + 1, r = b + k, s = b + k + 1;
                tris.AddRange(new[] { p, q, r, r, q, s, p, r, q, r, s, q });
            }
        }
    }

    static Mesh MakeMesh(List<Vector3> verts, List<int> tris)
    {
        var mesh = new Mesh { indexFormat = UnityEngine.Rendering.IndexFormat.UInt32 };
        mesh.SetVertices(verts);
        mesh.SetTriangles(tris, 0);
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();
        return mesh;
    }

    void ApplyColors(System.Random rng)
    {
        Color Hsv(float h, float s0, float s1, float v0, float v1) =>
            Color.HSVToRGB(h, s0 + (float)rng.NextDouble() * (s1 - s0), v0 + (float)rng.NextDouble() * (v1 - v0));
        roadInstance.color = Hsv((float)rng.NextDouble(), 0f, 0.25f, 0.15f, 0.45f);
        wallInstance.color = Hsv((float)rng.NextDouble(), 0.4f, 0.9f, 0.6f, 1f);
        groundInstance.color = Hsv((float)rng.NextDouble(), 0.2f, 0.7f, 0.35f, 0.8f);
    }

    /// <summary>
    /// 位置 local(このコースの座標)を中心線に投影し、中心線に沿った距離(0〜Length)を返す。
    /// hint の前後 window 点だけを探す(前回の点を渡すと速い)。見つけた点の番号を hint に返す。
    /// </summary>
    public float Project(Vector3 local, ref int hint, int window = 15)
    {
        var n = Center.Count;
        var best = hint;
        var bestDist = float.MaxValue;
        var from = hint < 0 ? 0 : hint - window;
        var to = hint < 0 ? n - 1 : hint + window;
        for (var k = from; k <= to; k++)
        {
            var i = ((k % n) + n) % n;
            var d = (Center[i] - local).sqrMagnitude;
            if (d < bestDist)
            {
                bestDist = d;
                best = i;
            }
        }
        hint = best;
        var next = (best + 1) % n;
        var seg = Center[next] - Center[best];
        var t = Mathf.Clamp01(Vector3.Dot(local - Center[best], seg) / Mathf.Max(seg.sqrMagnitude, 1e-6f));
        return cumulative[best] + t * seg.magnitude;
    }

    /// <summary>中心線の点 index の位置と進む向き(このコースの座標)。</summary>
    public (Vector3 position, Quaternion rotation) Pose(int index)
    {
        var i = ((index % Center.Count) + Center.Count) % Center.Count;
        return (Center[i], Quaternion.LookRotation(Tangent(i), Vector3.up));
    }
}
