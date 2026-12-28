using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using Unity.InferenceEngine;
using UnityEngine;

/// <summary>
/// 英文 → 文の埋め込み(all-MiniLM-L6-v2、384 次元、長さ 1)。デモの minilm の方策の入力に使う。
///
/// 単語分け: BERT(小文字)の WordPiece と同じ手順。
///   1. 小文字にしてアクセントを外し、空白と記号で区切る
///   2. 各単語を、辞書(vocab.txt)にあるいちばん長い先頭部分から順に切る(続きの部分は "##" 付き)。切れなければ [UNK]
///   3. 先頭に [CLS]、最後に [SEP] を付け、MaxLength に揃える(後ろは [PAD]、注意のマスクは 0)
/// モデル: 書き出した ONNX(入力 input_ids・attention_mask、出力 embedding)。単語ごとの出力の平均と正規化までモデルの中で行う。
/// </summary>
public class MiniLMEncoder : IDisposable
{
    public const int MaxLength = 32, Dim = 384;
    const int Cls = 101, Sep = 102, Pad = 0, Unk = 100;

    readonly Dictionary<string, int> vocab = new Dictionary<string, int>();
    readonly Worker worker;

    public MiniLMEncoder(ModelAsset model, TextAsset vocabText, BackendType backend = BackendType.CPU)
    {
        var lines = vocabText.text.Split('\n');
        for (var i = 0; i < lines.Length; i++)
        {
            var w = lines[i].TrimEnd('\r');
            if (w.Length > 0 && !vocab.ContainsKey(w)) vocab[w] = i;
        }
        worker = new Worker(ModelLoader.Load(model), backend);
    }

    /// <summary>文 → 単語の番号の列(長さ MaxLength)と、注意のマスク。</summary>
    public (int[] ids, int[] mask) Tokenize(string text)
    {
        var pieces = new List<int> { Cls };
        foreach (var word in BasicSplit(text))
        {
            WordPiece(word, pieces);
            if (pieces.Count >= MaxLength - 1) break;
        }
        if (pieces.Count > MaxLength - 1) pieces.RemoveRange(MaxLength - 1, pieces.Count - (MaxLength - 1));
        pieces.Add(Sep);
        var ids = new int[MaxLength];
        var mask = new int[MaxLength];
        for (var i = 0; i < MaxLength; i++)
        {
            ids[i] = i < pieces.Count ? pieces[i] : Pad;
            mask[i] = i < pieces.Count ? 1 : 0;
        }
        return (ids, mask);
    }

    /// <summary>文 → 埋め込み (384,)。</summary>
    public float[] Encode(string text)
    {
        var (ids, mask) = Tokenize(text);
        using var idsTensor = new Tensor<int>(new TensorShape(1, MaxLength), ids);
        using var maskTensor = new Tensor<int>(new TensorShape(1, MaxLength), mask);
        worker.SetInput("input_ids", idsTensor);
        worker.SetInput("attention_mask", maskTensor);
        worker.Schedule();
        var output = worker.PeekOutput("embedding") as Tensor<float>;
        return output.DownloadToArray();
    }

    /// <summary>小文字にしてアクセントを外し、空白で区切り、記号は 1 文字ずつの単語にする(BERT の BasicTokenizer と同じ)。</summary>
    public static List<string> BasicSplit(string text)
    {
        var normalized = text.ToLowerInvariant().Normalize(NormalizationForm.FormD);
        var words = new List<string>();
        var current = new StringBuilder();
        void Flush()
        {
            if (current.Length > 0) words.Add(current.ToString());
            current.Clear();
        }
        foreach (var c in normalized)
        {
            if (CharUnicodeInfo.GetUnicodeCategory(c) == UnicodeCategory.NonSpacingMark) continue;  // アクセント
            if (char.IsWhiteSpace(c) || char.IsControl(c)) Flush();
            else if (IsPunctuation(c))
            {
                Flush();
                words.Add(c.ToString());
            }
            else current.Append(c);
        }
        Flush();
        return words;
    }

    static bool IsPunctuation(char c)
    {
        // BERT と同じく、ASCII の文字・数字以外の印字できる文字と、Unicode の句読点を記号とみなす
        if ((c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126)) return true;
        return char.IsPunctuation(c);
    }

    void WordPiece(string word, List<int> output)
    {
        if (word.Length > 100)
        {
            output.Add(Unk);
            return;
        }
        var pieces = new List<int>();
        var start = 0;
        while (start < word.Length)
        {
            var end = word.Length;
            var found = -1;
            while (start < end)
            {
                var sub = (start > 0 ? "##" : "") + word.Substring(start, end - start);
                if (vocab.TryGetValue(sub, out var id))
                {
                    found = id;
                    break;
                }
                end--;
            }
            if (found < 0)
            {
                output.Add(Unk);  // 1 か所でも切れなければ、単語全体を [UNK] にする(BERT と同じ)
                return;
            }
            pieces.Add(found);
            start = end;
        }
        output.AddRange(pieces);
    }

    public void Dispose() => worker?.Dispose();
}
