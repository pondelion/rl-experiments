using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// 迷路(格子の部屋と壁)・鍵・扉・出口をまとめて持ち、迷路の番号から毎回同じ迷路を作る。
///
/// - 迷路: Size x Size の格子。壁を掘る迷路の作り方(深さ優先の掘り進め)で、どの 2 つの部屋の間も道が 1 本だけの迷路にする
/// - スタート: 迷路の番号から決めた部屋。出口はスタートから最も遠い部屋(必ず行き止まり = 入口が 1 つ)
/// - 扉: 出口の部屋の、ただ 1 つの入口をふさぐ。鍵を持って触れると開く
/// - 鍵: 出口・スタート以外の行き止まりの部屋の 1 つ(なければ、ほかの部屋の 1 つ)
///
/// 壁は、最も大きい迷路(MaxSize)の分を最初に全部作っておき、迷路ごとに表示・非表示を切り替える(作り直さない)。
/// 部屋 (行 r, 列 c) の中心は (c + 0.5, 0, r + 0.5) * CellSize。
/// </summary>
public class MazeRoom : MonoBehaviour
{
    public const int MaxSize = 14;

    /// <summary>部屋の 1 辺の長さ(m)。</summary>
    public float CellSize = 3f;

    /// <summary>
    /// 横の壁(z = r * CellSize の線の上、列 c の部分)。添字 r * MaxSize + c(r = 0〜MaxSize)。
    /// 縦の壁(x = c * CellSize の線の上、行 r の部分)。添字 r * (MaxSize + 1) + c(c = 0〜MaxSize)。
    /// </summary>
    public GameObject[] HorizontalWalls, VerticalWalls;

    public Transform Floor, Key, Door, Exit;

    /// <summary>今の迷路の大きさ・番号と、スタート・鍵・出口の部屋。</summary>
    public int Size { get; private set; }
    public int LayoutId { get; private set; }
    public Vector2Int StartCell { get; private set; }
    public Vector2Int KeyCell { get; private set; }
    public Vector2Int ExitCell { get; private set; }

    /// <summary>スタートでの向き(度)。迷路の番号から決める。</summary>
    public float StartYaw { get; private set; }

    /// <summary>今の迷路の道: Open[行, 列, 向き] = その部屋からその向きに道がある(参照用の制御 MazeAgent.OracleActions が使う)。</summary>
    public bool[,,] Open { get; private set; }

    static readonly Vector2Int[] Directions ={ new Vector2Int(1, 0), new Vector2Int(-1, 0), new Vector2Int(0, 1), new Vector2Int(0, -1) };

    /// <summary>迷路の番号 layoutId・大きさ size の迷路を作る(同じ番号・大きさなら毎回同じ迷路)。</summary>
    public void Generate(int layoutId, int size)
    {
        size = Mathf.Clamp(size, 2, MaxSize);
        Size = size;
        LayoutId = layoutId;
        var rng = new System.Random(layoutId * 16 + size);

        // ---- 迷路を掘る: open[r, c, d] = 部屋 (r, c) から向き d に道がある ----
        var open = new bool[size, size, 4];
        var visited = new bool[size, size];
        var stack = new Stack<Vector2Int>();
        var first = new Vector2Int(rng.Next(size), rng.Next(size));  // (x = 列, y = 行)
        visited[first.y, first.x] = true;
        stack.Push(first);
        while (stack.Count > 0)
        {
            var cell = stack.Peek();
            var candidates = new List<int>();
            for (var d = 0; d < 4; d++)
            {
                var n = cell + Directions[d];
                if (n.x >= 0 && n.x < size && n.y >= 0 && n.y < size && !visited[n.y, n.x]) candidates.Add(d);
            }
            if (candidates.Count == 0) { stack.Pop(); continue; }
            var dir = candidates[rng.Next(candidates.Count)];
            var next = cell + Directions[dir];
            open[cell.y, cell.x, dir] = true;
            open[next.y, next.x, dir ^ 1] = true;  // 反対の向き(0 と 1、2 と 3 が対)
            visited[next.y, next.x] = true;
            stack.Push(next);
        }

        Open = open;

        // ---- スタート・出口・鍵の部屋 ----
        StartCell = new Vector2Int(rng.Next(size), rng.Next(size));
        var dist = Distances(open, size, StartCell);
        var exit = StartCell;
        var leaves = new List<Vector2Int>();
        for (var r = 0; r < size; r++)
            for (var c = 0; c < size; c++)
            {
                var cell = new Vector2Int(c, r);
                if (dist[r, c] > dist[exit.y, exit.x]) exit = cell;
                if (Degree(open, cell) == 1) leaves.Add(cell);
            }
        ExitCell = exit;
        var keyChoices = leaves.FindAll(l => l != StartCell && l != ExitCell);
        if (keyChoices.Count == 0)
            for (var r = 0; r < size; r++)
                for (var c = 0; c < size; c++)
                {
                    var cell = new Vector2Int(c, r);
                    if (cell != StartCell && cell != ExitCell) keyChoices.Add(cell);
                }
        KeyCell = keyChoices[rng.Next(keyChoices.Count)];
        StartYaw = rng.Next(4) * 90f;

        // ---- 壁を表示する(道があるところと、大きさの外は消す) ----
        for (var r = 0; r <= MaxSize; r++)
            for (var c = 0; c < MaxSize; c++)
            {
                // 横の壁 (r, c): 部屋 (r - 1, c) と (r, c) の間
                var show = c < size && r <= size &&
                           !(r > 0 && r < size && open[r, c, 3]);
                HorizontalWalls[r * MaxSize + c].SetActive(show);
            }
        for (var r = 0; r < MaxSize; r++)
            for (var c = 0; c <= MaxSize; c++)
            {
                // 縦の壁 (r, c): 部屋 (r, c - 1) と (r, c) の間
                var show = r < size && c <= size &&
                           !(c > 0 && c < size && open[r, c, 1]);
                VerticalWalls[r * (MaxSize + 1) + c].SetActive(show);
            }

        // ---- 床・鍵・出口・扉を置く ----
        Floor.localPosition = new Vector3(size * CellSize / 2, 0, size * CellSize / 2);
        Floor.localScale = new Vector3(size * CellSize / 10f, 1, size * CellSize / 10f);
        Key.localPosition = CellCenter(KeyCell) + Vector3.up * 0.8f;
        Key.gameObject.SetActive(true);
        Exit.localPosition = CellCenter(ExitCell) + Vector3.up * 0.75f;
        // 出口の部屋のただ 1 つの入口に扉を置く
        for (var d = 0; d < 4; d++)
        {
            if (!open[ExitCell.y, ExitCell.x, d]) continue;
            var center = CellCenter(ExitCell) + new Vector3(Directions[d].x, 0, Directions[d].y) * (CellSize / 2);
            Door.localPosition = center + Vector3.up * 1f;
            Door.localRotation = Quaternion.Euler(0, d < 2 ? 90 : 0, 0);  // 縦の線(x 方向の隣)なら 90 度回す
        }
        Door.gameObject.SetActive(true);
    }

    /// <summary>部屋の中心(この部屋の座標で、床の高さ)。</summary>
    public Vector3 CellCenter(Vector2Int cell) => new Vector3((cell.x + 0.5f) * CellSize, 0, (cell.y + 0.5f) * CellSize);

    /// <summary>この部屋の座標の位置 local がどの部屋か。</summary>
    public Vector2Int CellOf(Vector3 local) =>
        new Vector2Int(Mathf.FloorToInt(local.x / CellSize), Mathf.FloorToInt(local.z / CellSize));

    /// <summary>部屋 from から部屋 to への最短の道で、次に入る部屋(from == to なら to)。</summary>
    public Vector2Int NextCellToward(Vector2Int from, Vector2Int to)
    {
        if (from == to) return to;
        var dist = Distances(Open, Size, to);  // to からの道のり。隣の部屋のうち 1 つ小さいものへ進む
        for (var d = 0; d < 4; d++)
        {
            if (!Open[from.y, from.x, d]) continue;
            var n = from + Directions[d];
            if (dist[n.y, n.x] == dist[from.y, from.x] - 1) return n;
        }
        return to;
    }

    static int Degree(bool[,,] open, Vector2Int cell)
    {
        var n = 0;
        for (var d = 0; d < 4; d++) if (open[cell.y, cell.x, d]) n++;
        return n;
    }

    /// <summary>start から各部屋までの道のりの部屋の数(幅優先の探索)。</summary>
    static int[,] Distances(bool[,,] open, int size, Vector2Int start)
    {
        var dist = new int[size, size];
        for (var r = 0; r < size; r++) for (var c = 0; c < size; c++) dist[r, c] = -1;
        var queue = new Queue<Vector2Int>();
        dist[start.y, start.x] = 0;
        queue.Enqueue(start);
        while (queue.Count > 0)
        {
            var cell = queue.Dequeue();
            for (var d = 0; d < 4; d++)
            {
                if (!open[cell.y, cell.x, d]) continue;
                var n = cell + Directions[d];
                if (dist[n.y, n.x] >= 0) continue;
                dist[n.y, n.x] = dist[cell.y, cell.x] + 1;
                queue.Enqueue(n);
            }
        }
        return dist;
    }
}
