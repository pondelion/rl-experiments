using UnityEngine;

/// <summary>
/// トマトの実 1 個の正解情報。GreenhouseGenerator が実の GameObject に付ける。
/// キーポイント 3 点はワールド座標で持つ(撮影時にカメラで画像へ投影する)。
/// </summary>
public class TomatoInstance : MonoBehaviour
{
    /// <summary>インスタンス番号(1 始まり。マスク画像の画素値と同じ。0 は背景)。</summary>
    public int Id;

    /// <summary>熟度。0 = 緑、1 = 赤。</summary>
    public float Ripeness;

    /// <summary>実の横方向の半径 [m]。</summary>
    public float Radius;

    /// <summary>果柄の切り取り位置(ヘタから果柄に沿って 1.5 cm 上)。</summary>
    public Vector3 Pedicel;

    /// <summary>ヘタの付け根(実の上のくぼみの中心)。</summary>
    public Vector3 Calyx;

    /// <summary>花落ち(実の下の端)。</summary>
    public Vector3 Blossom;

    public MeshRenderer Renderer;
}
