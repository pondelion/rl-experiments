using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// 場面の版 3: 実と葉の見た目の幅を広げ、実と紛らわしい物(花・つぼみ・収穫後のヘタ・丸まった葉)を足す。
/// 版 1・2 の作り方は変えない(版 3 のときだけここの関数を使う)。
///
/// - 実: 形(扁平〜縦長、溝の深さ、いびつさ)、大きさ(ミニトマトの果房が 3 割)、色(花落ち側から赤くなる色の境目、
///   緑・赤の色合い、まだら、傷の点)、つやを実ごとに変える。熟度(正解のクラス)は今までどおり ripeness で、
///   赤い部分の割合が ripeness にほぼ比例する模様にする。
/// - 葉: 小葉の形(幅、鋸歯、切れ込み、左右非対称、丸まり、ねじれ)、小葉の対の数、間の小さな小葉、垂れ具合、
///   色(濃い緑〜黄緑〜黄変、青みの緑、葉脈、まだら、褐色の斑点)、つやを変える。下葉の残る高さも株ごとに変える。
/// - 紛らわしい物: 果房の上の花房(黄色い花と緑のつぼみ)、収穫済みの果房(ヘタと果柄だけ残る)、強く丸まった小葉。
///   どれも正解の番号は 0(背景)。
/// 確率・範囲の一部は P(SceneParams。段 2 のエージェントが決める)から取る。既定値はこの版の作り方。
/// </summary>
public partial class GreenhouseGenerator
{
    // 版 3 の材質の一覧。固定の seed で 1 度だけ作り、場面ごとにそこから選ぶ(毎フレーム作り直すと重いため)。
    Material[,] fruitPaletteV3;          // [熟度の段, 色の変種]
    Material[] leafPaletteV3;
    Material[] leafYellowPaletteV3;      // 黄変した葉
    Material[] stemPaletteV3;
    Material flowerMatV3;
    Mesh[] leafletShapesV3;
    Mesh[] flowerShapesV3;
    const int FruitLevelsV3 = 16, FruitVariantsV3 = 6;

    /// <summary>版 3 の形(実・ヘタ・小葉・花)を作る。実とヘタの数は版 1・2 の配列をそのまま置き換える。</summary>
    void CreateShapesV3(System.Random rng)
    {
        BuildPalettesV3();
        tomatoShapes = new Mesh[24];
        tomatoTop = new float[24];
        tomatoBottom = new float[24];
        for (var i = 0; i < tomatoShapes.Length; i++)
            tomatoShapes[i] = Keep(ProceduralMeshesV3.Tomato(rng, out tomatoTop[i], out tomatoBottom[i]));
        calyxShapes = new Mesh[10];
        for (var i = 0; i < calyxShapes.Length; i++)
            calyxShapes[i] = Keep(ProceduralMeshesV3.Calyx(rng));
        leafletShapesV3 = new Mesh[48];
        for (var i = 0; i < leafletShapesV3.Length; i++)
            leafletShapesV3[i] = Keep(ProceduralMeshesV3.Leaflet(rng, rng.NextDouble() < P.curled_prob));
        flowerShapesV3 = new Mesh[6];
        for (var i = 0; i < flowerShapesV3.Length; i++)
            flowerShapesV3[i] = Keep(ProceduralMeshesV3.Flower(rng));
    }

    /// <summary>熟度 ripeness の実の材質を、色の変種から無作為に選ぶ。</summary>
    Material FruitMatV3(System.Random rng, float ripeness) =>
        fruitPaletteV3[Mathf.RoundToInt(ripeness * (FruitLevelsV3 - 1)), rng.Next(FruitVariantsV3)];

    /// <summary>1 株(版 3)。版 1・2 の BuildPlant と同じ骨組みに、葉・果房・花房の変化を足したもの。</summary>
    void BuildPlantV3(System.Random rng, Vector3 basePos, Vector3 aisleDir, bool withFruit)
    {
        var stem = new List<CombineInstance>();
        var leaves = new Dictionary<Material, List<CombineInstance>>();
        var flowers = new List<CombineInstance>();

        var stemPts = new List<Vector3> { basePos };
        var drift = new Vector3(Range(rng, -0.02f, 0.02f), 0f, Range(rng, -0.02f, 0.02f));
        const float topY = 2.4f, step = 0.15f;
        while (stemPts[stemPts.Count - 1].y < topY)
        {
            var last = stemPts[stemPts.Count - 1];
            drift += new Vector3(Range(rng, -0.012f, 0.012f), 0f, Range(rng, -0.012f, 0.012f));
            drift *= 0.9f;
            stemPts.Add(last + Vector3.up * step + drift);
        }
        var stemRadius = Range(rng, 0.005f, 0.011f);
        for (var i = 0; i + 1 < stemPts.Count; i++)
            stem.Add(Part(cylinder, ProceduralMeshes.Segment(stemPts[i], stemPts[i + 1], stemRadius)));
        var top = stemPts[stemPts.Count - 1];
        AddMesh("String", cylinder, ProceduralMeshes.Segment(top, new Vector3(top.x, 3.5f, top.z), 0.0015f), StringMaterial);

        // 株ごとの葉の色: 普段の 2 色と、下葉に多い黄変の 1 色。
        var green0 = leafPaletteV3[rng.Next(leafPaletteV3.Length)];
        var green1 = leafPaletteV3[rng.Next(leafPaletteV3.Length)];
        var yellow = leafYellowPaletteV3[rng.Next(leafYellowPaletteV3.Length)];
        var yellowProb = Range(rng, 0f, P.yellow_max);
        // 下葉を摘んだ高さ(版 1・2 は 0.85〜1.1 m で固定の幅)。低いと実の周りにも葉が残る。
        var angle = Range(rng, 0f, 360f);
        for (var h = basePos.y + Range(rng, 0.2f, Mathf.Max(0.2f, P.deleaf_max)); h < topY - 0.05f; h += Range(rng, 0.16f, 0.28f))
        {
            angle += 137.5f;
            var low = h < 1.2f;
            var mat = low && rng.NextDouble() < yellowProb ? yellow : (rng.NextDouble() < 0.5 ? green0 : green1);
            if (!leaves.TryGetValue(mat, out var list)) leaves[mat] = list = new List<CombineInstance>();
            BuildLeafV3(rng, StemAt(stemPts, h), Quaternion.Euler(0f, angle, 0f) * Vector3.forward, stem, list);
        }

        // 果房。ミニトマトの株(3 割)は小さい実が多く付く。実の列では、下の果房の一部が収穫済み(ヘタだけ)になる。
        // 実の無い列の株も、半分は収穫済みの果房を持つ。
        var cherry = rng.NextDouble() < P.cherry_prob;
        var harvested = withFruit ? (rng.NextDouble() < P.harvested_prob ? rng.Next(1, 3) : 0) : (rng.NextDouble() < P.harvested_prob ? 99 : 0);
        var k = 0;
        var trussTop = basePos.y;
        for (var h = basePos.y + Range(rng, 0.3f, 0.45f); h < 1.95f; h += Range(rng, 0.22f, 0.3f), k++)
        {
            var bare = k < harvested;
            if (!withFruit && !bare) break;
            var dir = Quaternion.Euler(0f, Range(rng, -60f, 60f), 0f) * aisleDir;
            var baseRipeness = Mathf.Clamp01(1.15f - (h - 0.45f) / 1.0f + Range(rng, -0.15f, 0.15f) + P.ripeness_shift);
            if (cherry) BuildTruss(rng, StemAt(stemPts, h), dir, baseRipeness, stem, 6, 13, 0.012f, 0.02f, bare);
            else BuildTruss(rng, StemAt(stemPts, h), dir, baseRipeness, stem, 3, 7, 0.022f, 0.045f, bare);
            trussTop = h;
        }

        // 花房: 果房の上(実の無い株は 1.5 m より上)に 1〜3 房。
        var fh = Mathf.Max(trussTop, basePos.y + 1.35f) + Range(rng, 0.2f, 0.3f);
        for (var n = rng.Next(1, 4); n > 0 && fh < topY - 0.1f; n--, fh += Range(rng, 0.2f, 0.3f))
            BuildFlowerTruss(rng, StemAt(stemPts, fh), Quaternion.Euler(0f, Range(rng, -90f, 90f), 0f) * aisleDir, stem, flowers);

        AddCombined("Stem", stem, stemPaletteV3[rng.Next(stemPaletteV3.Length)]);
        foreach (var kv in leaves) AddCombined("Leaves", kv.Value, kv.Key);
        if (flowers.Count > 0) AddCombined("Flowers", flowers, flowerMatV3);
    }

    /// <summary>複葉 1 枚(版 3)。小葉の対の数・間の小さな小葉・垂れ具合・長さを変える。</summary>
    void BuildLeafV3(System.Random rng, Vector3 start, Vector3 dir, List<CombineInstance> stem, List<CombineInstance> leaves)
    {
        var length = Range(rng, 0.25f, 0.6f);
        var rise = Range(rng, 0.1f, 0.5f);
        var fall = Range(rng, 0.35f, 1.2f);  // 大きいほど垂れる(しおれた葉)
        var side = Vector3.Cross(Vector3.up, dir).normalized;
        System.Func<float, Vector3> rachis = t => start + dir * (length * t) + Vector3.up * (length * (rise * t - fall * t * t));
        const int segments = 6;
        for (var i = 0; i < segments; i++)
            stem.Add(Part(cylinder, ProceduralMeshes.Segment(rachis((float)i / segments), rachis((float)(i + 1) / segments), 0.003f)));

        var big = leafletShapesV3[rng.Next(leafletShapesV3.Length)];
        var small = leafletShapesV3[rng.Next(leafletShapesV3.Length)];
        var pairs = rng.Next(2, 5);
        for (var j = 0; j < pairs; j++)
        {
            var t = 0.25f + 0.6f * j / Mathf.Max(1, pairs - 1);
            AddLeafletPair(rng, rachis, side, t, big, length * Range(rng, 0.28f, 0.42f) * (1.1f - 0.3f * t), leaves);
            // 対の間の小さな小葉(トマトの葉の特徴)。
            if (j + 1 < pairs && rng.NextDouble() < 0.6)
                AddLeafletPair(rng, rachis, side, t + 0.3f / pairs, small, length * Range(rng, 0.08f, 0.15f), leaves);
        }
        var end = rachis(1f);
        var endDir = (end - rachis(0.98f)).normalized;
        leaves.Add(Part(big, Matrix4x4.TRS(end, Quaternion.LookRotation(endDir, Vector3.up), Vector3.one * length * Range(rng, 0.28f, 0.4f))));
    }

    void AddLeafletPair(System.Random rng, System.Func<float, Vector3> rachis, Vector3 side, float t, Mesh shape, float size, List<CombineInstance> leaves)
    {
        var p = rachis(t);
        var tangent = (rachis(t + 0.02f) - p).normalized;
        foreach (var s in new[] { -1f, 1f })
        {
            var d = (side * s + tangent * Range(rng, 0.3f, 0.9f) + Vector3.up * Range(rng, -0.4f, 0.3f)).normalized;
            var roll = Quaternion.Euler(0f, 0f, Range(rng, -35f, 35f));
            leaves.Add(Part(shape, Matrix4x4.TRS(p, Quaternion.LookRotation(d, Vector3.up) * roll, Vector3.one * size * Range(rng, 0.85f, 1.15f))));
        }
    }

    /// <summary>花房: 花梗に沿って 4〜8 個の黄色い花と緑のつぼみが付く。</summary>
    void BuildFlowerTruss(System.Random rng, Vector3 start, Vector3 dir, List<CombineInstance> stem, List<CombineInstance> flowers)
    {
        var side = Vector3.Cross(Vector3.up, dir).normalized;
        var p = start;
        var points = new List<Vector3> { p };
        var n = rng.Next(4, 9);
        for (var k = 0; k < n; k++)
        {
            dir = (Quaternion.Euler(0f, Range(rng, -20f, 20f), 0f) * dir).normalized;
            p += dir * Range(rng, 0.02f, 0.035f) - Vector3.up * Range(rng, 0f, 0.01f);
            points.Add(p);
            var attach = p + side * ((k % 2 == 0 ? 1f : -1f) * 0.008f);
            var hang = (Vector3.down + dir * Range(rng, -0.3f, 0.6f) + side * Range(rng, -0.4f, 0.4f)).normalized;
            var head = attach + hang * Range(rng, 0.012f, 0.025f);
            stem.Add(Part(cylinder, ProceduralMeshes.Segment(attach, head, 0.0012f)));
            var rot = Quaternion.FromToRotation(Vector3.up, -hang) * Quaternion.Euler(0f, Range(rng, 0f, 360f), 0f);
            if (rng.NextDouble() < 0.6)
            {
                // 開いた花(花弁は下向きに反る)。花の下側を緑のがくが包む。
                flowers.Add(Part(flowerShapesV3[rng.Next(flowerShapesV3.Length)], Matrix4x4.TRS(head, rot * Quaternion.Euler(180f, 0f, 0f), Vector3.one * Range(rng, 0.008f, 0.013f))));
                stem.Add(Part(calyxShapes[rng.Next(calyxShapes.Length)], Matrix4x4.TRS(head, rot, Vector3.one * 0.006f)));
            }
            else
            {
                // つぼみ: がくに包まれた縦長の小さな粒。
                var r = Range(rng, 0.003f, 0.005f);
                stem.Add(Part(tomatoShapes[rng.Next(tomatoShapes.Length)], Matrix4x4.TRS(head - hang * r, rot, new Vector3(r, r * 1.7f, r))));
                stem.Add(Part(calyxShapes[rng.Next(calyxShapes.Length)], Matrix4x4.TRS(head, rot * Quaternion.Euler(180f, 0f, 0f), Vector3.one * r * 1.6f)));
            }
        }
        for (var i = 0; i + 1 < points.Count; i++)
            stem.Add(Part(cylinder, ProceduralMeshes.Segment(points[i], points[i + 1], 0.0025f)));
    }

    // ---- 材質(模様のテクスチャはコードで描く) ----

    void BuildPalettesV3()
    {
        if (fruitPaletteV3 != null) return;
        var rng = MakeRng(20261229, 2000);

        // 実: 熟度の段ごとに色の変種を作る。赤い部分は花落ち側(下)から広がる。
        fruitPaletteV3 = new Material[FruitLevelsV3, FruitVariantsV3];
        for (var v = 0; v < FruitVariantsV3; v++)
        {
            var green = Color.HSVToRGB(Range(rng, 0.23f, 0.31f), Range(rng, 0.45f, 0.85f), Range(rng, 0.35f, 0.62f));
            var red = Color.HSVToRGB(Range(rng, 0.0f, 0.025f), Range(rng, 0.85f, 0.97f), Range(rng, 0.55f, 0.75f));
            var shoulder = rng.NextDouble() < 0.4 ? Range(rng, 0.15f, 0.35f) : 0f;  // 肩(ヘタの周り)が濃い緑
            var spots = rng.NextDouble() < 0.3 ? rng.Next(2, 7) : 0;
            var edge = Range(rng, 0.05f, 0.2f);
            var seed = rng.Next();
            var smooth = Range(rng, 0.55f, 0.85f);
            for (var l = 0; l < FruitLevelsV3; l++)
            {
                var ripeness = (float)l / (FruitLevelsV3 - 1);
                var tex = FruitTexture(new System.Random(seed), ripeness, green, red, shoulder, spots, edge);
                var m = new Material(FruitMaterials[0]) { name = $"FruitV3_{l}_{v}" };
                m.SetFloat("_EnvironmentReflections", 0f);
                m.EnableKeyword("_ENVIRONMENTREFLECTIONS_OFF");
                m.SetColor("_BaseColor", Color.white);
                m.SetTexture("_BaseMap", tex);
                m.SetFloat("_Smoothness", smooth);
                fruitPaletteV3[l, v] = m;
            }
        }

        // 葉: 普段の緑(濃い・明るい・青み)と黄変。
        leafPaletteV3 = new Material[20];
        for (var i = 0; i < leafPaletteV3.Length; i++)
        {
            var u = rng.NextDouble();
            var c = u < 0.6 ? Color.HSVToRGB(Range(rng, 0.22f, 0.3f), Range(rng, 0.6f, 0.85f), Range(rng, 0.25f, 0.45f))
                  : u < 0.8 ? Color.HSVToRGB(Range(rng, 0.17f, 0.22f), Range(rng, 0.55f, 0.8f), Range(rng, 0.38f, 0.55f))
                  : Color.HSVToRGB(Range(rng, 0.28f, 0.36f), Range(rng, 0.4f, 0.65f), Range(rng, 0.2f, 0.35f));
            leafPaletteV3[i] = LeafMaterial(rng, c, 0f, false, $"LeafV3_{i}");
        }
        leafYellowPaletteV3 = new Material[8];
        for (var i = 0; i < leafYellowPaletteV3.Length; i++)
        {
            var c = Color.HSVToRGB(Range(rng, 0.13f, 0.2f), Range(rng, 0.55f, 0.8f), Range(rng, 0.4f, 0.6f));
            leafYellowPaletteV3[i] = LeafMaterial(rng, c, Range(rng, 0.2f, 0.7f), rng.NextDouble() < 0.5, $"LeafYellowV3_{i}");
        }

        stemPaletteV3 = new Material[4];
        for (var i = 0; i < stemPaletteV3.Length; i++)
        {
            var m = new Material(StemMaterial) { name = $"StemV3_{i}" };
            m.SetColor("_BaseColor", Color.HSVToRGB(Range(rng, 0.17f, 0.27f), Range(rng, 0.5f, 0.75f), Range(rng, 0.3f, 0.45f)));
            stemPaletteV3[i] = m;
        }
        flowerMatV3 = new Material(LeafMaterials[0]) { name = "FlowerV3" };
        flowerMatV3.SetColor("_BaseColor", new Color(0.95f, 0.8f, 0.12f));
    }

    Material LeafMaterial(System.Random rng, Color c, float yellowEdge, bool brownSpots, string name)
    {
        var m = new Material(LeafMaterials[0]) { name = name };
        m.SetColor("_BaseColor", Color.white);
        m.SetTexture("_BaseMap", LeafTexture(rng, c, yellowEdge, brownSpots));
        m.SetFloat("_Smoothness", Range(rng, 0.1f, 0.55f));
        return m;
    }

    /// <summary>
    /// 実の模様。テクスチャの縦(v)は 0 = 花落ち(下)、1 = ヘタ(上)。v が ripeness より下の部分が赤くなり
    /// (境目は edge の幅でぼかし、なみ打たせる)、緑から黄・橙を通って赤に変わる。
    /// </summary>
    static Texture2D FruitTexture(System.Random rng, float ripeness, Color green, Color red, float shoulder, int spots, float edge)
    {
        const int w = 64, h = 64;
        var ph = new float[6];
        for (var i = 0; i < ph.Length; i++) ph[i] = (float)rng.NextDouble() * 6.283f;
        var spotPos = new Vector2[spots];
        for (var i = 0; i < spots; i++) spotPos[i] = new Vector2((float)rng.NextDouble(), 0.15f + 0.7f * (float)rng.NextDouble());
        var redNow = Color.Lerp(new Color(0.85f, 0.42f, 0.08f), red, Mathf.SmoothStep(0.3f, 0.95f, ripeness));
        var mid = new Color(0.78f, 0.62f, 0.16f);
        var px = new Color[w * h];
        for (var y = 0; y < h; y++)
            for (var x = 0; x < w; x++)
            {
                float u = (x + 0.5f) / w, v = (y + 0.5f) / h, a = u * 6.283f;
                var wave = 0.6f * Mathf.Sin(2 * a + ph[0]) + 0.4f * Mathf.Sin(3 * a + 5 * v + ph[1]);
                var t = Mathf.Clamp01((ripeness * 1.15f - 0.05f - v + 0.08f * wave) / (2 * edge) + 0.5f);
                var c = t < 0.5f ? Color.Lerp(green, mid, 2 * t) : Color.Lerp(mid, redNow, 2 * t - 1);
                if (ripeness < 0.95f) c = Color.Lerp(c, c * (1 - shoulder), Mathf.SmoothStep(0.7f, 0.95f, v));
                var mottle = 1f + 0.06f * Mathf.Sin(5 * a + 9 * v + ph[2]) * Mathf.Sin(4 * a - 7 * v + ph[3]);
                c *= mottle;
                foreach (var s in spotPos)
                {
                    var du = Mathf.Abs(u - s.x); du = Mathf.Min(du, 1 - du);
                    if (du * du * 4 + (v - s.y) * (v - s.y) < 0.0006f) c = Color.Lerp(c, new Color(0.35f, 0.28f, 0.12f), 0.7f);
                }
                c.a = 1f;
                px[y * w + x] = c;
            }
        var tex = new Texture2D(w, h, TextureFormat.RGBA32, true) { wrapModeU = TextureWrapMode.Repeat, wrapModeV = TextureWrapMode.Clamp };
        tex.SetPixels(px);
        tex.Apply();
        return tex;
    }

    /// <summary>葉の模様。横(u)は小葉の幅(0.5 = 主脈)、縦(v)は付け根から先。主脈・側脈・まだら・縁の黄変・褐色の斑点。</summary>
    static Texture2D LeafTexture(System.Random rng, Color c, float yellowEdge, bool brownSpots)
    {
        const int w = 32, h = 64;
        var ph = (float)rng.NextDouble() * 6.283f;
        var veins = 5f + 4f * (float)rng.NextDouble();
        var yellowC = new Color(0.75f, 0.68f, 0.18f);
        var spots = new List<Vector2>();
        if (brownSpots) for (var i = rng.Next(3, 9); i > 0; i--) spots.Add(new Vector2((float)rng.NextDouble(), (float)rng.NextDouble()));
        var px = new Color[w * h];
        for (var y = 0; y < h; y++)
            for (var x = 0; x < w; x++)
            {
                float u = (x + 0.5f) / w, v = (y + 0.5f) / h, d = Mathf.Abs(u - 0.5f);
                var col = c * (1f + 0.08f * Mathf.Sin(11 * u + 7 * v + ph) * Mathf.Sin(5 * u - 13 * v));
                col = Color.Lerp(col, yellowC, yellowEdge * Mathf.SmoothStep(0.25f, 0.5f, d));
                if (d < 0.03f) col = Color.Lerp(col, new Color(0.6f, 0.75f, 0.35f), 0.45f);                 // 主脈
                else if (Mathf.Abs(Mathf.Repeat(v * veins - d * 3f, 1f) - 0.5f) < 0.06f) col *= 1.12f;  // 側脈
                foreach (var s in spots)
                    if ((u - s.x) * (u - s.x) + (v - s.y) * (v - s.y) * 0.25f < 0.003f) col = new Color(0.33f, 0.24f, 0.1f);
                col.a = 1f;
                px[y * w + x] = col;
            }
        var tex = new Texture2D(w, h, TextureFormat.RGBA32, true) { wrapMode = TextureWrapMode.Clamp };
        tex.SetPixels(px);
        tex.Apply();
        return tex;
    }
}

/// <summary>版 3 の形。ProceduralMeshes の形に、いびつさ・鋸歯・丸まりなどの変化を足したもの。</summary>
public static class ProceduralMeshesV3
{
    /// <summary>
    /// トマトの実(版 3)。扁平〜縦長、溝の数と深さ、ゆるいいびつさ(低い周波数の凹凸)を変える。
    /// 凹凸は sin(θ) を掛けるので、軸の上の点(ヘタと花落ち)は動かない(キーポイントの位置は版 1 と同じ式)。
    /// </summary>
    public static Mesh Tomato(System.Random rng, out float topY, out float bottomY)
    {
        const int nu = 28, nv = 18;
        var lobes = rng.Next(3, 10);
        var lobeAmp = 0.12f * (float)rng.NextDouble();
        var flat = rng.NextDouble() < 0.15 ? 1.05f + 0.3f * (float)rng.NextDouble() : 0.62f + 0.33f * (float)rng.NextDouble();
        var bump = new float[3];
        var bumpPhase = new float[3];
        for (var i = 0; i < 3; i++) { bump[i] = 0.05f * (float)rng.NextDouble(); bumpPhase[i] = 6.283f * (float)rng.NextDouble(); }
        var taper = 0.15f * ((float)rng.NextDouble() - 0.3f);  // 正: 下すぼまり
        const float dimpleDepth = 0.08f, dimpleWidth = 0.35f;
        var verts = new Vector3[(nu + 1) * (nv + 1)];
        var uvs = new Vector2[verts.Length];
        for (var v = 0; v <= nv; v++)
        {
            var theta = Mathf.PI * v / nv;
            for (var u = 0; u <= nu; u++)
            {
                var phi = 2f * Mathf.PI * u / nu;
                var s = Mathf.Sin(theta);
                var r = 1f + lobeAmp * Mathf.Cos(lobes * phi) * s * s + taper * Mathf.Cos(theta) * s;
                for (var i = 0; i < 3; i++) r += bump[i] * Mathf.Cos((i + 1) * phi + bumpPhase[i] + 2f * theta) * s;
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
        var mesh = new Mesh { name = "TomatoV3", vertices = verts, uv = uvs, triangles = tris };
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();
        return mesh;
    }

    /// <summary>ヘタ(版 3)。がく片 5〜7 枚、長さ・幅・反り具合を変える。</summary>
    public static Mesh Calyx(System.Random rng)
    {
        var sepals = rng.Next(5, 8);
        const int n = 4;
        var len = 0.7f + 0.7f * (float)rng.NextDouble();
        var width = 0.12f + 0.1f * (float)rng.NextDouble();
        var curl = 0.1f + 0.35f * (float)rng.NextDouble();
        var verts = new List<Vector3>();
        var tris = new List<int>();
        var phase = (float)rng.NextDouble() * Mathf.PI * 2f;
        for (var s = 0; s < sepals; s++)
        {
            var phi = phase + 2f * Mathf.PI * s / sepals + 0.3f * ((float)rng.NextDouble() - 0.5f);
            var dir = new Vector3(Mathf.Cos(phi), 0f, Mathf.Sin(phi));
            var side = new Vector3(-dir.z, 0f, dir.x);
            var l = len * (0.8f + 0.4f * (float)rng.NextDouble());
            var baseIndex = verts.Count;
            for (var i = 0; i <= n; i++)
            {
                var t = (float)i / n;
                var p = dir * (0.15f + l * t) + Vector3.up * (0.05f - curl * t * t);
                verts.Add(p - side * width * (1f - t));
                verts.Add(p + side * width * (1f - t));
            }
            for (var i = 0; i < n; i++)
            {
                int a = baseIndex + i * 2;
                tris.AddRange(new[] { a, a + 2, a + 1, a + 1, a + 2, a + 3 });
            }
        }
        var mesh = new Mesh { name = "CalyxV3", vertices = verts.ToArray(), triangles = tris.ToArray() };
        mesh.RecalculateNormals();
        return mesh;
    }

    /// <summary>
    /// 小葉(版 3)。付け根が原点で +Z の向きに長さ 1。縁の鋸歯・大きな切れ込み・左右非対称・先の垂れ・
    /// 幅の向きの丸まり(curled = true のときは筒に近いほど強く丸まる)・ねじれを変える。UV は u = 幅、v = 長さ。
    /// </summary>
    public static Mesh Leaflet(System.Random rng, bool curled)
    {
        const int nl = 16, nw = 7;
        float R(float a, float b) => a + (b - a) * (float)rng.NextDouble();
        var width = R(0.3f, 0.7f);
        var teeth = R(5f, 14f);
        var toothAmp = R(0f, 0.12f);
        var lobeDepth = rng.NextDouble() < 0.4 ? R(0.1f, 0.45f) : 0f;
        var lobeCount = rng.Next(1, 4);
        var asym = R(-0.15f, 0.15f);
        var droop = R(0f, 0.35f);
        var fold = R(0f, 0.4f);
        var curl = curled ? R(0.75f, 0.95f) : R(-0.35f, 0.35f);  // 1 で筒に巻く。負は下向きに巻く
        var twist = R(-0.6f, 0.6f);
        var verts = new Vector3[(nl + 1) * nw];
        var uvs = new Vector2[verts.Length];
        for (var i = 0; i <= nl; i++)
        {
            var t = (float)i / nl;
            var env = Mathf.Pow(Mathf.Max(0f, Mathf.Sin(Mathf.PI * Mathf.Pow(t, 0.75f))), 0.9f);
            var rot = Quaternion.Euler(0f, 0f, Mathf.Rad2Deg * twist * t);
            for (var j = 0; j < nw; j++)
            {
                var s = -1f + 2f * j / (nw - 1);  // -1 = 左の縁、1 = 右の縁
                var sideScale = 1f + asym * Mathf.Sign(s);
                var tooth = 1f - toothAmp * Mathf.Abs(Mathf.Sin(teeth * Mathf.PI * t + (s > 0 ? 0.7f : 0f)));
                var lobe = 1f - lobeDepth * Mathf.Pow(Mathf.Max(0f, Mathf.Sin(lobeCount * Mathf.PI * t * 1.2f)), 6f);
                var half = 0.5f * width * env * sideScale * tooth * lobe;
                // 丸まり: 幅の向きの断面を、角度 curl·π の円弧に沿わせる。
                var phi = curl * Mathf.PI * s;
                float x, y;
                if (Mathf.Abs(curl) < 1e-3f) { x = s * half; y = 0f; }
                else { var r = half / (curl * Mathf.PI); x = r * Mathf.Sin(phi); y = r * (1f - Mathf.Cos(phi)); }
                y += fold * Mathf.Abs(x);
                var p = rot * new Vector3(x, y, 0f);
                verts[i * nw + j] = new Vector3(p.x, p.y - droop * t * t, t);
                uvs[i * nw + j] = new Vector2((s + 1f) * 0.5f, t);
            }
        }
        var tris = new int[nl * (nw - 1) * 6];
        var k = 0;
        for (var i = 0; i < nl; i++)
            for (var j = 0; j + 1 < nw; j++)
            {
                int a = i * nw + j, b = a + 1, c = a + nw, d = c + 1;
                tris[k++] = a; tris[k++] = c; tris[k++] = b;
                tris[k++] = b; tris[k++] = c; tris[k++] = d;
            }
        var mesh = new Mesh { name = "LeafletV3", vertices = verts, uv = uvs, triangles = tris };
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();
        return mesh;
    }

    /// <summary>花: 5〜6 枚の細い花弁が放射状に出て、先が下(−Y)へ反る。半径 1。</summary>
    public static Mesh Flower(System.Random rng)
    {
        var petals = rng.Next(5, 7);
        const int n = 4;
        var recurve = 0.2f + 0.5f * (float)rng.NextDouble();
        var verts = new List<Vector3>();
        var tris = new List<int>();
        var phase = (float)rng.NextDouble() * Mathf.PI * 2f;
        for (var s = 0; s < petals; s++)
        {
            var phi = phase + 2f * Mathf.PI * s / petals;
            var dir = new Vector3(Mathf.Cos(phi), 0f, Mathf.Sin(phi));
            var side = new Vector3(-dir.z, 0f, dir.x);
            var baseIndex = verts.Count;
            for (var i = 0; i <= n; i++)
            {
                var t = (float)i / n;
                var w = 0.22f * Mathf.Sin(Mathf.PI * Mathf.Pow(Mathf.Max(t, 0.05f), 0.7f));
                var p = dir * (0.1f + 0.9f * t) - Vector3.up * (recurve * t * t);
                verts.Add(p - side * w);
                verts.Add(p + side * w);
            }
            for (var i = 0; i < n; i++)
            {
                int a = baseIndex + i * 2;
                tris.AddRange(new[] { a, a + 2, a + 1, a + 1, a + 2, a + 3 });
            }
        }
        var mesh = new Mesh { name = "Flower", vertices = verts.ToArray(), triangles = tris.ToArray() };
        mesh.RecalculateNormals();
        return mesh;
    }
}
