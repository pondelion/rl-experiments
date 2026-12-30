using System;

/// <summary>
/// 場面の版 3 の設定のうち、外(Python の段 2 のエージェント)から 1 場面ずつ決められるもの。
/// 既定値は版 3 の作り方そのもの(何も渡さなければ版 3 と同じ場面・同じ乱数の引き方になる)。
/// 「値」の項目は負の値のとき、版 3 と同じく乱数で決める。
/// 版 3 以上の場面でだけ使う(版 1・2 の作り方は変えない)。
/// </summary>
[Serializable]
public class SceneParams
{
    // ---- 確率(場面ごとに 1 回、この確率で決める) ----
    public float one_row_prob = 0.5f;    // 実を付ける列が 1 列になる確率(それ以外は 2〜3 列。実のない場面を除く)
    public float empty_prob = 0.05f;     // 実のない場面
    public float closeup_prob = 0.15f;   // 実 1 個の手前から撮るドアップ
    public float far_prob = 0.1f;        // 列の端の外から通路に沿って撮る遠景
    public float[] weather = new float[0];  // sunny / cloudy / rainy / dawn_dusk / night_lamp の重み(空なら等しい確率)
    public float cherry_prob = 0.3f;     // 株がミニトマトになる確率
    public float harvested_prob = 0.5f;  // 株の下の果房が収穫済み(ヘタだけ)になる確率
    public float curled_prob = 0.08f;    // 小葉の形が強く丸まる確率

    // ---- 範囲の上限・ずらし ----
    public float yellow_max = 0.6f;      // 株ごとの「下葉が黄変する確率」を 0〜この値で決める
    public float deleaf_max = 1.1f;      // 株ごとの下葉の残る高さ(株元から)を 0.2 m〜この値 [m] で決める
    public float ripeness_shift = 0f;    // 果房の熟度に足す値(正で赤い実が増える)
    public float sun_scale = 1f;         // 太陽(夜はランプ)の明るさの倍率

    // ---- 値(負なら版 3 と同じく乱数で決める) ----
    public float cam_dist = -1f;         // 普通の構図の、列からカメラまでの距離 [m](版 3 は 0.45〜1.1)
    public float cam_height = -1f;       // 普通の構図のカメラの高さ [m](版 3 は 0.6〜1.8)
    public float fov = -1f;              // 縦の画角 [度](版 3 は 50〜70)
}
