// exp00011 の Web のデモ: 撮った RGB を、ページの深度の推定(site/app.js の window.rlDepth。ONNX Runtime Web で INT8 の ONNX を動かす)に渡し、
// 推定の深度を C# の配列に書いて NbvDemo.OnDepth を呼ぶ。
mergeInto(LibraryManager.library, {
  // 0: ページに推定の仕組みが無い、1: モデルの準備中、2: 使える、3: 準備に失敗した
  NbvDepthStatus: function () {
    var d = window.rlDepth;
    return d ? d.status : 0;
  },
  // id: 頼みの番号、rgbPtr: RGB (n, n, 3) uint8(行は下から)、outPtr: 深度 (n, n) float32 を書く C# の配列
  NbvDepthRequest: function (id, rgbPtr, outPtr, n) {
    var rgb = HEAPU8.slice(rgbPtr, rgbPtr + n * n * 3);
    var send = typeof SendMessage !== "undefined" ? SendMessage : Module.SendMessage;
    window.rlDepth.run(rgb).then(function (depth) {
      HEAPF32.set(depth, outPtr >> 2);
      send("Demo", "OnDepth", String(id));
    }, function (e) {
      console.error(e);
      send("Demo", "OnDepth", String(-1 - id));
    });
  },
});
