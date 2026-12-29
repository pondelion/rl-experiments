using UnityEngine;

/// <summary>
/// 温室の場面の形をコードで作る(トマトの実・小葉・ヘタ・円柱)。
/// どれも 1 つの Mesh を返し、呼び出し側が位置・向き・大きさを決めて置く(または CombineMeshes でまとめる)。
/// </summary>
public static class ProceduralMeshes
{
    /// <summary>
    /// トマトの実。半径 1 の球を縦につぶし、縦の溝(lobes 本)と、上のヘタの付け根のくぼみを付ける。
    /// 軸は +Y(上がヘタ側)。topY・bottomY は、軸の上の表面の高さ(キーポイントの位置に使う)。
    /// </summary>
    public static Mesh Tomato(System.Random rng, out float topY, out float bottomY)
    {
        const int nu = 28, nv = 18;
        var lobes = rng.Next(4, 8);
        var lobeAmp = 0.02f + 0.05f * (float)rng.NextDouble();
        var flat = 0.72f + 0.18f * (float)rng.NextDouble();  // 縦の長さ / 横の長さ
        const float dimpleDepth = 0.08f, dimpleWidth = 0.35f;
        var verts = new Vector3[(nu + 1) * (nv + 1)];
        var uvs = new Vector2[verts.Length];
        for (var v = 0; v <= nv; v++)
        {
            var theta = Mathf.PI * v / nv;  // 0 = 上(ヘタ側)
            for (var u = 0; u <= nu; u++)
            {
                var phi = 2f * Mathf.PI * u / nu;
                var s = Mathf.Sin(theta);
                var r = 1f + lobeAmp * Mathf.Cos(lobes * phi) * s * s;
                var y = flat * Mathf.Cos(theta) - dimpleDepth * Mathf.Exp(-(theta / dimpleWidth) * (theta / dimpleWidth));
                verts[v * (nu + 1) + u] = new Vector3(r * s * Mathf.Cos(phi), y, r * s * Mathf.Sin(phi));
                uvs[v * (nu + 1) + u] = new Vector2((float)u / nu, 1f - (float)v / nv);
            }
        }
        var tris = new int[nu * nv * 6];
        var k = 0;
        for (var v = 0; v < nv; v++)
            for (var u = 0; u < nu; u++)
            {
                int a = v * (nu + 1) + u, b = a + 1, c = a + nu + 1, d = c + 1;
                tris[k++] = a; tris[k++] = b; tris[k++] = c;
                tris[k++] = b; tris[k++] = d; tris[k++] = c;
            }
        topY = flat - dimpleDepth;
        bottomY = -flat;
        var mesh = new Mesh { name = "Tomato", vertices = verts, uv = uvs, triangles = tris };
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();
        return mesh;
    }

    /// <summary>
    /// 小葉 1 枚。付け根が原点で +Z の向きに長さ 1、幅 width(長さに対する比)。
    /// 先へ行くほど下に垂れ(droop)、主脈で V の字に折れる(fold)。両面を描く材質で使う。
    /// </summary>
    public static Mesh Leaflet(float width, float droop, float fold)
    {
        const int nl = 10;
        var verts = new Vector3[(nl + 1) * 3];
        for (var i = 0; i <= nl; i++)
        {
            var t = (float)i / nl;
            var half = 0.5f * width * Mathf.Pow(Mathf.Max(0f, Mathf.Sin(Mathf.PI * Mathf.Pow(t, 0.75f))), 0.9f);  // sin(π) が浮動小数で僅かに負になり NaN になるのを防ぐ
            var y = -droop * t * t;
            verts[i * 3 + 0] = new Vector3(-half, y + fold * half, t);
            verts[i * 3 + 1] = new Vector3(0f, y, t);
            verts[i * 3 + 2] = new Vector3(half, y + fold * half, t);
        }
        var tris = new int[nl * 2 * 6];
        var k = 0;
        for (var i = 0; i < nl; i++)
            for (var j = 0; j < 2; j++)
            {
                int a = i * 3 + j, b = a + 1, c = a + 3, d = c + 1;
                tris[k++] = a; tris[k++] = c; tris[k++] = b;
                tris[k++] = b; tris[k++] = c; tris[k++] = d;
            }
        var mesh = new Mesh { name = "Leaflet", vertices = verts, triangles = tris };
        mesh.RecalculateNormals();
        return mesh;
    }

    /// <summary>ヘタ。原点から 5 枚のがく片が放射状に出て、先が少し下に反る。半径 1(実の半径に合わせて拡大する)。</summary>
    public static Mesh Calyx(System.Random rng)
    {
        const int sepals = 5, n = 4;
        var verts = new System.Collections.Generic.List<Vector3>();
        var tris = new System.Collections.Generic.List<int>();
        var phase = (float)rng.NextDouble() * Mathf.PI * 2f;
        for (var s = 0; s < sepals; s++)
        {
            var phi = phase + 2f * Mathf.PI * s / sepals;
            var dir = new Vector3(Mathf.Cos(phi), 0f, Mathf.Sin(phi));
            var side = new Vector3(-dir.z, 0f, dir.x);
            var baseIndex = verts.Count;
            for (var i = 0; i <= n; i++)
            {
                var t = (float)i / n;
                var w = 0.18f * (1f - t);
                var p = dir * (0.15f + 0.85f * t) + Vector3.up * (0.05f - 0.25f * t * t);
                verts.Add(p - side * w);
                verts.Add(p + side * w);
            }
            for (var i = 0; i < n; i++)
            {
                int a = baseIndex + i * 2;
                tris.AddRange(new[] { a, a + 2, a + 1, a + 1, a + 2, a + 3 });
            }
        }
        var mesh = new Mesh { name = "Calyx", vertices = verts.ToArray(), triangles = tris.ToArray() };
        mesh.RecalculateNormals();
        return mesh;
    }

    /// <summary>円柱の側面(ふたなし)。半径 1、+Y の向きに 0 から 1。</summary>
    public static Mesh Cylinder(int segments = 8)
    {
        var verts = new Vector3[(segments + 1) * 2];
        var normals = new Vector3[verts.Length];
        for (var i = 0; i <= segments; i++)
        {
            var phi = 2f * Mathf.PI * i / segments;
            var n = new Vector3(Mathf.Cos(phi), 0f, Mathf.Sin(phi));
            verts[i * 2] = n;
            verts[i * 2 + 1] = n + Vector3.up;
            normals[i * 2] = normals[i * 2 + 1] = n;
        }
        var tris = new int[segments * 6];
        for (var i = 0; i < segments; i++)
        {
            int a = i * 2;
            tris[i * 6 + 0] = a; tris[i * 6 + 1] = a + 1; tris[i * 6 + 2] = a + 2;
            tris[i * 6 + 3] = a + 1; tris[i * 6 + 4] = a + 3; tris[i * 6 + 5] = a + 2;
        }
        return new Mesh { name = "Cylinder", vertices = verts, normals = normals, triangles = tris };
    }

    /// <summary>単位の円柱を、点 a から b まで半径 radius で置く行列(CombineMeshes 用)。</summary>
    public static Matrix4x4 Segment(Vector3 a, Vector3 b, float radius)
    {
        var d = b - a;
        return Matrix4x4.TRS(a, Quaternion.FromToRotation(Vector3.up, d), new Vector3(radius, d.magnitude, radius));
    }
}
