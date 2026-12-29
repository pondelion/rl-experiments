// 正解データ用: 物体のインスタンスの番号と、カメラからの距離(視線の向きの深度、m)を浮動小数の画像に書く。
// R = 番号(_GTId。描く前にコマンドバッファで全体の値として設定する。0 = 正解の対象でない物・背景)、G = 深度。
// 照明・霧・色の変換を通さないので、番号は整数のまま読み出せる。葉の裏も描くため両面を描く。
Shader "Hidden/GT/InstanceId"
{
    Properties
    {
        // 深度の比べ方。GroundTruthCapture が、深度バッファの向き(D3D などは奥 = 0 の逆向き)に合わせて設定する。
        [Enum(UnityEngine.Rendering.CompareFunction)] _GTZTest ("ZTest", Float) = 4
    }
    SubShader
    {
        Pass
        {
            ZWrite On
            ZTest [_GTZTest]
            Cull Off
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            float _GTId;  // Properties に書かない(材質の値ではなく、全体の値を使うため)

            struct v2f
            {
                float4 pos : SV_POSITION;
                float depth : TEXCOORD0;
            };

            v2f vert(float4 vertex : POSITION)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(vertex);
                o.depth = -UnityObjectToViewPos(vertex).z;
                return o;
            }

            float4 frag(v2f i) : SV_Target
            {
                return float4(_GTId, i.depth, 0, 1);
            }
            ENDCG
        }
    }
}
