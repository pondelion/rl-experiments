using UnityEngine;

/// <summary>
/// 部屋 1 つ(床・四方の壁・物 3 個・台 2 個・部屋の照明)と、エピソードごとの配置・見た目の設定。
///
/// 配置(エピソードの配置の番号を乱数の種にして決める):
///   - 物 3 個: 目標(指示された色と形)、目標と色だけ同じで形の違う物、目標と形だけ同じで色の違う物。
///     色だけ・形だけでは目標を選べない。並びの順はランダム。
///   - 台 2 個: 目標の色の台と、それと違う色の台。
///   - 物・台・台車は、壁から離し、互いに重ならないように置く。台車の向きはランダム。
/// 見た目: 床と壁の色、部屋の照明の明るさと色味を変える。0 は既定の見た目。
///   1(学習)と 2(学習で使っていない見た目)は、色の鮮やかさ・明るさ・照明の明るさの範囲が重ならない。
/// </summary>
public class FetchRoom : MonoBehaviour
{
    public const float Size = 8f, WallHeight = 1.2f, PadSize = 1f, Margin = 0.9f;
    /// <summary>まとめて置くカリキュラム(Reach < 0)の、距離の上限 0 のときの半径(m)。物 3 個・台 2 個・台車が重ならずに入る大きさ。</summary>
    public const float ClusterBase = 2f;
    public static readonly string[] ColorNames = { "red", "green", "blue", "yellow" };
    public static readonly string[] ShapeNames = { "cube", "sphere", "cylinder" };
    public static readonly Color[] Colors =
    {
        new Color(0.85f, 0.15f, 0.12f), new Color(0.15f, 0.7f, 0.2f), new Color(0.15f, 0.3f, 0.9f), new Color(0.95f, 0.85f, 0.1f),
    };

    /// <summary>形ごとのメッシュ(ShapeNames の順)と、そのときの大きさ。</summary>
    public Mesh[] ShapeMeshes;
    public Vector3[] ShapeScales;

    public Transform[] Objects;
    public Renderer[] Pads;
    public Renderer Floor;
    public Renderer[] Walls;
    public Light RoomLight;

    /// <summary>今のエピソードの物の色・形、台の色、目標の物と台の番号。</summary>
    public readonly int[] ObjectColor = new int[3], ObjectShape = new int[3], PadColor = new int[2];
    public int TargetObject { get; private set; }
    public int TargetPad { get; private set; }

    /// <summary>部屋の一辺(m)。学習・評価はいつも Size(8 m)。デモだけ Resize で変えられる(学習で見ていない大きさ)。</summary>
    public float RoomSize { get; private set; } = Size;

    MaterialPropertyBlock block;

    /// <summary>床と壁(Walls は北・南・東・西の順)を一辺 size の部屋に作り直す。次の Setup から配置もこの広さになる。</summary>
    public void Resize(float size)
    {
        RoomSize = size;
        var half = size / 2;
        Floor.transform.localScale = new Vector3(size, 0.1f, size);
        Walls[0].transform.localPosition = new Vector3(0, WallHeight / 2, half + 0.05f);
        Walls[1].transform.localPosition = new Vector3(0, WallHeight / 2, -half - 0.05f);
        Walls[2].transform.localPosition = new Vector3(half + 0.05f, WallHeight / 2, 0);
        Walls[3].transform.localPosition = new Vector3(-half - 0.05f, WallHeight / 2, 0);
        Walls[0].transform.localScale = Walls[1].transform.localScale = new Vector3(size + 0.2f, WallHeight, 0.1f);
        Walls[2].transform.localScale = Walls[3].transform.localScale = new Vector3(0.1f, WallHeight, size);
        RoomLight.range = Mathf.Max(12f, size * 1.5f);
    }

    /// <summary>エピソードの配置と見た目を作り、台車の位置と向き(部屋の中の座標)を返す。</summary>
    public (Vector3 position, Quaternion rotation) Setup(FetchEpisode episode)
    {
        var rng = new System.Random(episode.Seed);
        block ??= new MaterialPropertyBlock();

        // 台: 目標の色と、それと違う色
        PadColor[0] = episode.PadColor;
        PadColor[1] = (episode.PadColor + 1 + rng.Next(ColorNames.Length - 1)) % ColorNames.Length;
        TargetPad = 0;

        // 物: 目標、色だけ同じ、形だけ同じ。順はランダム
        var otherShape = (episode.TargetShape + 1 + rng.Next(ShapeNames.Length - 1)) % ShapeNames.Length;
        var otherColor = (episode.TargetColor + 1 + rng.Next(ColorNames.Length - 1)) % ColorNames.Length;
        var specs = new[] { (episode.TargetColor, episode.TargetShape), (episode.TargetColor, otherShape), (otherColor, episode.TargetShape) };
        var order = new[] { 0, 1, 2 };
        for (var i = 2; i > 0; i--)
        {
            var j = rng.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }
        for (var i = 0; i < 3; i++)
        {
            (ObjectColor[i], ObjectShape[i]) = specs[order[i]];
            if (order[i] == 0) TargetObject = i;
        }

        // 位置: 台 2 個 → 物 3 個 → 台車 の順に、重ならない所を選ぶ
        var placed = new Vector2[6];
        var radius = new float[6];
        var count = 0;
        // near >= 0 なら、placed[near] からの距離が「重ならない最小の距離 + reach」以内の所だけを選ぶ(カリキュラム)。
        // reach が 0 のとき(near = -1)は、乱数の使い方も含めてカリキュラムを入れる前と同じ
        // Reach < 0 のときは別のカリキュラム: 物・台・台車をすべて、部屋の中のランダムな中心から ClusterBase + |Reach| 以内に置く
        // (目標だけを近くに置くと「近い物を近い台へ」で解けてしまうので、目標でない物・台も同じだけ近くにする)
        var cluster = episode.Reach < 0;
        var reach = Mathf.Abs(episode.Reach) / 100f;
        var clusterRadius = ClusterBase + reach;
        var centerHalf = Mathf.Max(0f, RoomSize / 2 - Margin - clusterRadius);
        var center = cluster
            ? new Vector2((float)(rng.NextDouble() * 2 - 1) * centerHalf, (float)(rng.NextDouble() * 2 - 1) * centerHalf)
            : Vector2.zero;
        Vector2 Place(float r, int near = -1)
        {
            for (var attempt = 0; ; attempt++)
            {
                var half = RoomSize / 2 - Margin;
                var p = new Vector2((float)(rng.NextDouble() * 2 - 1) * half, (float)(rng.NextDouble() * 2 - 1) * half);
                var ok = true;
                for (var k = 0; k < count && ok; k++) ok = Vector2.Distance(p, placed[k]) >= r + radius[k];
                if (ok && near >= 0) ok = Vector2.Distance(p, placed[near]) <= r + radius[near] + reach;
                if (ok && cluster) ok = Vector2.Distance(p, center) <= clusterRadius;
                if (ok || attempt > (near >= 0 || cluster ? 5000 : 200))
                {
                    placed[count] = p;
                    radius[count++] = r;
                    return p;
                }
            }
        }

        for (var i = 0; i < 2; i++)
        {
            var p = Place(0.9f);
            Pads[i].transform.localPosition = new Vector3(p.x, 0.01f, p.y);
            SetColor(Pads[i], Colors[PadColor[i]]);
        }
        for (var i = 0; i < 3; i++)
        {
            var p = Place(0.6f, !cluster && reach > 0 && i == TargetObject ? 0 : -1);  // 目標の物は目標の台(placed[0])の近く
            var obj = Objects[i];
            obj.SetParent(transform, false);
            var shape = ObjectShape[i];
            obj.GetComponent<MeshFilter>().sharedMesh = ShapeMeshes[shape];
            obj.localScale = ShapeScales[shape];
            obj.localPosition = new Vector3(p.x, ShapeScales[shape].y * (shape == 2 ? 1f : 0.5f), p.y);
            obj.localRotation = Quaternion.Euler(0, (float)rng.NextDouble() * 360f, 0);
            var collider = obj.GetComponent<Collider>();
            collider.enabled = true;
            SetColor(obj.GetComponent<Renderer>(), Colors[ObjectColor[i]]);
        }
        var start = Place(0.7f, !cluster && reach > 0 ? 2 + TargetObject : -1);  // 台車は目標の物の近く
        var yaw = (float)rng.NextDouble() * 360f;

        ApplyLook(episode.Look, rng);
        return (new Vector3(start.x, 0f, start.y), Quaternion.Euler(0, yaw, 0));
    }

    /// <summary>見た目(床・壁の色、照明)。0 既定、1 学習、2 学習で使っていない範囲。</summary>
    void ApplyLook(int look, System.Random rng)
    {
        float R(float a, float b) => a + (float)rng.NextDouble() * (b - a);
        // 範囲を 2 つ持つ値(学習で使っていない見た目は、学習の範囲の外の両側から選ぶ)
        float Outside(float lowA, float lowB, float highA, float highB) => rng.Next(2) == 0 ? R(lowA, lowB) : R(highA, highB);

        Color floor, wall, light;
        float intensity;
        if (look == 0)
        {
            floor = new Color(0.55f, 0.55f, 0.55f);
            wall = new Color(0.8f, 0.78f, 0.72f);
            light = Color.white;
            intensity = 1f;
        }
        else if (look == 1)
        {
            floor = Color.HSVToRGB(R(0f, 1f), R(0f, 0.2f), R(0.35f, 0.85f));
            wall = Color.HSVToRGB(R(0f, 1f), R(0f, 0.2f), R(0.45f, 0.9f));
            light = Color.HSVToRGB(R(0.05f, 0.15f), R(0f, 0.15f), 1f);
            intensity = R(0.7f, 1.3f);
        }
        else
        {
            floor = Color.HSVToRGB(R(0f, 1f), R(0.25f, 0.4f), Outside(0.15f, 0.3f, 0.88f, 0.95f));
            wall = Color.HSVToRGB(R(0f, 1f), R(0.25f, 0.4f), Outside(0.2f, 0.4f, 0.92f, 1f));
            light = Color.HSVToRGB(R(0.55f, 0.65f), R(0.15f, 0.3f), 1f);
            intensity = Outside(0.4f, 0.6f, 1.4f, 1.6f);
        }
        SetColor(Floor, floor);
        foreach (var w in Walls) SetColor(w, wall);
        RoomLight.color = light;
        RoomLight.intensity = intensity;
    }

    void SetColor(Renderer renderer, Color color)
    {
        block.Clear();
        block.SetColor("_Color", color);
        renderer.SetPropertyBlock(block);
    }

    /// <summary>部屋の中の座標 p(水平面)が乗っている台の番号。どの台にも乗っていなければ -1。</summary>
    public int PadAt(Vector3 localPosition)
    {
        for (var i = 0; i < Pads.Length; i++)
        {
            var d = localPosition - Pads[i].transform.localPosition;
            if (Mathf.Abs(d.x) <= PadSize / 2 && Mathf.Abs(d.z) <= PadSize / 2) return i;
        }
        return -1;
    }
}
