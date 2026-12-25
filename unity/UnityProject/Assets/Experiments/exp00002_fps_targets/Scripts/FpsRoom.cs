using UnityEngine;

/// <summary>
/// 的を撃つ課題の部屋。床・4 枚の壁・柱・的・ライトをまとめて持ち、エピソードごとに見た目と配置を変える。
///
/// - 部屋は Size x Size(m)の正方形。中心がこの GameObject の位置
/// - 見た目: 壁・床・柱の色、ライトの明るさと向きを毎回ランダムにする(見た目が変わっても的を見つけられるように)
/// - 柱: 毎回ランダムな位置に置く。的が柱の陰に隠れることがある
/// - 的: Targets の数だけ置く。自分から MinTargetDistance 以上離し、柱・ほかの的と重ならない位置に置く
/// </summary>
public class FpsRoom : MonoBehaviour
{
    public float Size = 16f;
    public Renderer Floor;
    public Renderer[] Walls;
    public Transform[] Pillars;
    public FpsTarget[] Targets;
    public Light Sun;

    /// <summary>的を自分からこれ以上離して置く(m)。すぐ目の前に出ないようにする。</summary>
    public float MinTargetDistance = 3f;

    /// <summary>
    /// 柱の色を変えるために、柱ごとに個別のマテリアルを使う。
    /// renderer.material を使うと実行中にマテリアルが複製されるので、最初の 1 回で取っておく。
    /// </summary>
    Material floorMaterial, wallMaterial, pillarMaterial;

    void Awake()
    {
        floorMaterial = Floor.material;
        wallMaterial = new Material(Walls[0].sharedMaterial);
        foreach (var w in Walls) w.sharedMaterial = wallMaterial;
        pillarMaterial = new Material(Pillars[0].GetComponent<Renderer>().sharedMaterial);
        foreach (var p in Pillars) p.GetComponent<Renderer>().sharedMaterial = pillarMaterial;
    }

    /// <summary>壁・床・柱の色、ライトの明るさと向き、柱の位置をランダムに変える。</summary>
    public void RandomizeLooks()
    {
        // 的(赤と白)と見分けがつくよう、彩度を抑えた色にする
        floorMaterial.color = Color.HSVToRGB(Random.value, Random.Range(0f, 0.3f), Random.Range(0.3f, 0.7f));
        wallMaterial.color = Color.HSVToRGB(Random.value, Random.Range(0f, 0.4f), Random.Range(0.4f, 0.9f));
        pillarMaterial.color = Color.HSVToRGB(Random.value, Random.Range(0f, 0.4f), Random.Range(0.2f, 0.8f));
        Sun.intensity = Random.Range(0.6f, 1.4f);
        Sun.transform.rotation = Quaternion.Euler(Random.Range(35f, 80f), Random.Range(0f, 360f), 0);

        foreach (var pillar in Pillars)
            pillar.localPosition = RandomFloorPosition(margin: 2f, height: pillar.localScale.y / 2);
        Physics.SyncTransforms(); // 動かした柱の当たり判定を、下の重なりの確認に間に合わせる
    }

    /// <summary>部屋の中のランダムな位置(壁から margin 以上離す)。</summary>
    public Vector3 RandomFloorPosition(float margin, float height)
    {
        var half = Size / 2 - margin;
        return new Vector3(Random.Range(-half, half), height, Random.Range(-half, half));
    }

    /// <summary>エージェントを置く位置(柱と重ならない、床から高さ 1 m の位置)。</summary>
    public Vector3 RandomAgentPosition()
    {
        var position = Vector3.zero;
        for (var attempt = 0; attempt < 50; attempt++)
        {
            position = RandomFloorPosition(margin: 1.5f, height: 1f);
            if (IsFree(position, 0.6f)) break; // 体の半径 0.4 + 余裕。床からは 0.4 離れる
        }
        return position;
    }

    /// <summary>部屋の座標の位置を中心とする球が、何の当たり判定とも重ならないか。</summary>
    bool IsFree(Vector3 localPosition, float radius) =>
        !Physics.CheckSphere(transform.TransformPoint(localPosition), radius, ~0, QueryTriggerInteraction.Ignore);

    /// <summary>すべての的を置き直す。</summary>
    public void PlaceAllTargets(Vector3 agentLocalPosition)
    {
        // いったん遠くへ退かして、置き直す位置の重なりの確認に前の位置が入らないようにする
        foreach (var t in Targets) t.transform.localPosition = new Vector3(0, -100, 0);
        Physics.SyncTransforms();
        foreach (var t in Targets) Respawn(t, agentLocalPosition);
    }

    /// <summary>的を 1 つ、条件を満たすランダムな位置に置き直す。</summary>
    public void Respawn(FpsTarget target, Vector3 agentLocalPosition)
    {
        target.transform.localPosition = new Vector3(0, -100, 0);
        Physics.SyncTransforms();
        var position = Vector3.zero;
        for (var attempt = 0; attempt < 50; attempt++)
        {
            position = RandomFloorPosition(margin: 1f, height: Random.Range(1.0f, 2.0f));
            var farFromAgent = Vector3.Distance(Flat(position), Flat(agentLocalPosition)) >= MinTargetDistance;
            // 柱・ほかの的と重ならない(的の半径 0.5 + 余裕。高さ 1.0 以上なので床には届かない)
            var free = IsFree(position, 0.7f);
            if (farFromAgent && free) break;
        }
        target.transform.localPosition = position;
        Physics.SyncTransforms();
    }

    /// <summary>的(板)を、縦の軸だけ回して指定の位置の方へ向ける。</summary>
    public void FaceTargetsTo(Vector3 worldPosition)
    {
        foreach (var t in Targets)
        {
            var toViewer = worldPosition - t.transform.position;
            toViewer.y = 0;
            if (toViewer.sqrMagnitude > 1e-6f) t.transform.rotation = Quaternion.LookRotation(toViewer);
        }
    }

    static Vector3 Flat(Vector3 v) => new Vector3(v.x, 0, v.z);
}
