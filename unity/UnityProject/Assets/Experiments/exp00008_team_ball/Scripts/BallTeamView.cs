using UnityEngine;

/// <summary>
/// 条件 5(カメラの画像)用: 橙のチームのカメラが描くあいだだけ、青と橙の材質の色を入れ替える。
///
/// 光線の観測は「味方・相手・自分のゴール・相手のゴール」を自分のチームから見た向きで並べている。
/// 画像も同じにするため、どちらのチームのカメラにも「味方と自分のゴールは青、相手と相手のゴールは橙」に映す。
/// 場は東西で左右対称なので、色を入れ替えた橙の視界は、青の視界と同じ見え方になる。
/// </summary>
[RequireComponent(typeof(Camera))]
public class BallTeamView : MonoBehaviour
{
    public int Team;
    public Material Blue, Orange;

    static bool registered;

    void OnEnable()
    {
        if (registered) return;
        registered = true;
        Camera.onPreRender += cam => Swap(cam);
        Camera.onPostRender += cam => Swap(cam);  // 描き終えたらもう一度入れ替えて元に戻す
    }

    static void Swap(Camera cam)
    {
        var view = cam.GetComponent<BallTeamView>();
        if (view == null || view.Team != 1) return;
        (view.Blue.color, view.Orange.color) = (view.Orange.color, view.Blue.color);
    }
}
