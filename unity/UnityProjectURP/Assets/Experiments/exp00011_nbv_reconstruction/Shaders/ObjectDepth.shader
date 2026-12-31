// 正解データ用: 物の番号(_GTId。対象の物 = 1、床 = 0)と、カメラからの奥行き(視線の向き、m)を浮動小数の画像に書く。
// exp00010 の Hidden/GT/InstanceId と同じ作り(照明・霧・色の変換を通さない。両面を描く)。
Shader "Hidden/GT/ObjectDepth"
{
    Properties
    {
        // 深度の比べ方。NbvCapture が、深度バッファの向き(D3D などは奥 = 0 の逆向き)に合わせて設定する。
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

            float _GTId;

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
