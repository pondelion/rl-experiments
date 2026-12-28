"""指示の文の埋め込み(all-MiniLM-L6-v2、384 次元)。

all-MiniLM-L6-v2(sentence-transformers)は、BERT 型の 6 層・隠れ 384 の文の埋め込みのモデル(重み 2,270 万個)。
公式の使い方どおり、単語ごとの出力を空きを除いて平均し(mean pooling)、長さ 1 に正規化する。
重みは学習しない(固定)。学習のときは Unity から届く単語の番号を文に戻して埋め込み、同じ文の結果は覚えておく。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from instructions import MAX_TOKENS, detokenize

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384


class SentenceEmbedder:
    """文 → 埋め込み (384,)。同じ文は 1 回だけ計算する。"""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
        self.cache: dict[bytes, np.ndarray] = {}

    @torch.no_grad()
    def embed(self, texts: list[str]) -> np.ndarray:
        """文のリスト → (n, 384) の埋め込み(長さ 1)。"""
        batch = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        out = self.model(**batch).last_hidden_state  # (n, 単語, 384)
        mask = batch["attention_mask"].unsqueeze(-1).float()  # (n, 単語, 1)
        pooled = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)  # (n, 単語, 384) → (n, 384)
        return F.normalize(pooled, dim=-1).cpu().numpy()

    def tokens_to_embeddings(self, tokens: np.ndarray) -> np.ndarray:
        """単語の番号 (B, MAX_TOKENS) → 埋め込み (B, 384)。"""
        keys = [row.astype(np.int16).tobytes() for row in tokens.round()]
        new = {k: row for k, row in zip(keys, tokens) if k not in self.cache}
        if new:
            vectors = self.embed([detokenize(row) for row in new.values()])
            self.cache.update(zip(new.keys(), vectors))
        return np.stack([self.cache[k] for k in keys])

    def replace_tokens(self, obs: np.ndarray) -> np.ndarray:
        """観測 (B, 画像 + 1 + MAX_TOKENS) の最後の単語の番号を、文の埋め込みに置き換える (B, 画像 + 1 + 384)。"""
        return np.concatenate([obs[:, :-MAX_TOKENS], self.tokens_to_embeddings(obs[:, -MAX_TOKENS:])], axis=1)
