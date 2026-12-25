using UnityEngine;

/// <summary>ミニマップのカメラの描く範囲を、画面の右上の正方形(画面の高さの 36%)に合わせる。</summary>
[RequireComponent(typeof(Camera))]
public class MinimapRect : MonoBehaviour
{
    void LateUpdate()
    {
        var height = 0.36f;
        var width = height * Screen.height / Mathf.Max(1, Screen.width);
        GetComponent<Camera>().rect = new Rect(1 - width - 0.01f, 1 - height - 0.01f, width, height);
    }
}
