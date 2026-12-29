# cv-experiments(コミット 54a6228)の segmentation/instance_segmentation/lib_common/postprocess.py から写した。
"""GTR 系(クラスが sigmoid)の最終の予測を、COCO の結果の形式の予測にする。"""
import torch
import torch.nn.functional as F
from einops import rearrange
from lib_common.vision.masks import mask_to_rle


TOP_K = 100


@torch.no_grad()
def rfdetr_to_predictions(logits: torch.Tensor, boxes: torch.Tensor, masks: torch.Tensor, metas: list[dict],
                          pad_size: int | None = None, crop_to_box: bool = False, min_score: float = 0.0,
                          with_query: bool = False, top_k: int = TOP_K) -> list[dict]:
    """RF-DETR 系(クラスが sigmoid)の最終の予測を、COCO の結果の形式にする(公式の PostProcess と同じ手順)。

    1. クラスの確率(sigmoid)を Q × K 個並べ、上位 top_k 個(クエリ, クラス)を選ぶ。スコア = その確率
    2. 選んだクエリのマスクを元の画像の大きさに拡大縮小し(入力は transforms.square_eval_transforms の正方形)、値 > 0 を物体にする
    3. 枠(0〜1 の cx, cy, w, h)を元の画像の画素の x, y, 幅, 高さにする

    Args:
        logits: クラスの値 (B, Q, K)。
        boxes: 枠 (B, Q, 4)。0〜1 の cx, cy, w, h。
        masks: マスクの値 (B, Q, h, w)。
        metas: 画像ごとの image_id・orig_size(data.collate の meta)。
        pad_size: None なら入力は transforms.square_eval_transforms の正方形。数なら transforms.eval_transforms
            (長い辺をこの S にして右と下を埋めた入力。GTR 系など)。
        crop_to_box: True なら、各マスクの予測の枠の外を 0 にする(D-FINE-seg の cleanup_masks と同じ。枠の中だけでマスクの
            損失を掛ける学習(GTR 系の mask_loss="box_crop")では、枠の外を学習しないため)。
        min_score: この点数より低い予測を、マスクを元の大きさにする前に捨てる(既定 0 は捨てない。画像の評価は捨てない。
            mot/ の検出の保存で、点数の低い予測のマスクの計算を省くため)。
        with_query: True なら各予測に、それを出したクエリの番号 "query" を付ける(mot/exp00201 の F3・F4 で、検出ごとのクエリの
            特徴を取り出すため。既定は付けない)。
        top_k: 1 枚あたりに残す予測の数(既定は COCO の 100。LVIS の評価は 300)。

    Returns:
        予測の並び。各要素は {"image_id", "category_id"(1 始まり), "segmentation"(RLE), "score", "bbox"}(with_query なら "query" も)。
    """
    preds = []
    for i, meta in enumerate(metas):
        prob = logits[i].float().sigmoid()  # (Q, K)
        k = prob.shape[1]
        scores, idx = rearrange(prob, "q k -> (q k)").topk(min(top_k, prob.numel()))  # (Q × K,) から上位 R 個
        if min_score > 0:
            keep = scores >= min_score
            scores, idx = scores[keep], idx[keep]
            if len(idx) == 0:  # 点数が min_score 以上の予測がない画像(予測なし)
                continue
        qi, labels = idx // k, idx % k  # (R,)
        h, w = meta["orig_size"]
        m = rearrange(masks[i, qi].float(), "r h w -> 1 r h w")
        if pad_size is None:  # 正方形に拡大縮小した入力: そのまま元の大きさへ
            m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)  # (1, R, h, w) -> (1, R, H, W)
            xywh = boxes[i, qi].float() * torch.tensor([w, h, w, h], device=boxes.device)  # (R, 4) 画素の cx, cy, w, h
        else:  # 長い辺を S にして埋めた入力: S × S に戻し、埋めた部分を除いてから元の大きさへ
            scale = pad_size / max(h, w)
            rh, rw = round(h * scale), round(w * scale)
            m = F.interpolate(m, size=(pad_size, pad_size), mode="bilinear", align_corners=False)[:, :, :rh, :rw]
            m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)  # (1, R, rh, rw) -> (1, R, H, W)
            xywh = boxes[i, qi].float() * pad_size / scale  # 0〜1(S × S の中)→ 元の画像の画素
        binary = rearrange(m, "1 r h w -> r h w") > 0  # (R, H, W)
        xywh[:, 2:] = xywh[:, 2:].clamp(min=0)  # 幅・高さが負の枠(GTR 系で起こりうる)は 0 にする
        xywh[:, :2] -= xywh[:, 2:] / 2  # 中心 → 左上
        if crop_to_box:  # 枠(x0 ≤ x < x1、y0 ≤ y < y1)の外を 0 にする: (R, H, W)
            xs = torch.arange(w, device=binary.device)[None, None, :]
            ys = torch.arange(h, device=binary.device)[None, :, None]
            x0, y0 = xywh[:, 0, None, None], xywh[:, 1, None, None]
            x1, y1 = x0 + xywh[:, 2, None, None], y0 + xywh[:, 3, None, None]
            binary = binary & (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
        for b, s, c, bb, q in zip(binary.cpu().numpy(), scores.tolist(), labels.tolist(), xywh.tolist(), qi.tolist()):
            preds.append({"image_id": meta["image_id"], "category_id": c + 1, "segmentation": mask_to_rle(b),
                          "score": s, "bbox": bb, **({"query": q} if with_query else {})})
    return preds
