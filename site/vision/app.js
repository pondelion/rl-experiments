// cv-experiments(コミット 208ddc7)の site/ から写した。exp00010 用に、読み込むパスを site/vision/ に変え、Unity の場面を入力に足した(loadUnity・canvasVideo)。
// また、独立したページではなく exp のページ(site/app.js)の中に組み込む形にした: mount(入れ物, registry の URL) で画面を作り、
// ページを移るときに unmount() で推論・Unity・画面の取り込みを止める。
// 画像のモデルのデモの画面と推論の繰り返し(タスクによらない)。
//
// 流れ: registry(site/vision/*.json)を読む → タスク・モデルを選ぶ → 入手先(YouTube・手元の動画・カメラ)から <video> を得る →
// 1 コマずつ、タスクの前処理 → ONNX Runtime Web で推論 → タスクの後処理 → 元の 1 コマに結果を重ねて描く、を繰り返す。
// タスクごとの処理は registry(site/vision/<exp>.json) の module(site/vision/tasks/*.js)に分けてあり、createTask(model) が
// {preprocess, postprocess, draw} を返す決まり。タスク・モデルを足すときは registry(site/vision/<exp>.json) と site/vision/tasks/ だけを変える。

import { createSession, fetchWithProgress } from "./lib/runtime.js";
import { cameraVideo, canvasVideo, captureElement, embedYouTube, fileVideo, imageFile, parseYouTubeId } from "./lib/sources.js";

const $ = (id) => document.getElementById(id);
const state = { registry: null, task: null, model: null, source: "youtube", running: false, stopSource: null, unity: null, unityBuild: null };
const sessions = new Map(); // モデルの id → {session, backend, task}(読み込みは 1 回だけ)

/** @param {string} text 状態の表示。 */
const status = (text) => { $("status").textContent = text; };

/** デモの画面の HTML(入れ物の中身)。 */
const MARKUP = `
<section class="panel controls">
  <label>タスク <select id="task"></select></label>
  <label>モデル <select id="model"></select></label>
  <label>実行の場所
    <select id="backend">
      <option value="auto">自動(WebGPU → WASM)</option>
      <option value="webgpu">WebGPU</option>
      <option value="wasm">WASM(CPU)</option>
    </select>
  </label>
  <label>スコアの閾値 <input id="threshold" type="range" min="0.05" max="0.95" step="0.05"> <span id="threshold-value"></span></label>
  <p id="model-info" class="muted small"></p>
</section>
<section class="panel">
  <div class="tabs" role="tablist">
    <button class="tab" data-source="unity" role="tab">Unity の場面</button>
    <button class="tab" data-source="youtube" role="tab">YouTube</button>
    <button class="tab" data-source="file" role="tab">手元の動画・画像</button>
    <button class="tab" data-source="camera" role="tab">カメラ</button>
  </div>
  <div class="source" data-source="unity" hidden>
    <div class="row">
      <button id="unity-load">Unity の場面を読み込む</button>
      <button id="unity-next" disabled>次の場面</button>
      <label>自動で場面を変える
        <select id="unity-auto" disabled>
          <option value="0">しない</option>
          <option value="5">5 秒ごと</option>
          <option value="10">10 秒ごと</option>
        </select>
      </label>
      <label><input id="unity-free" type="checkbox" disabled> カメラを自分で動かす</label>
    </div>
    <p class="muted small">
      学習に使ったものと同じ作り方のトマト温室の場面を、ブラウザの中の Unity で描き、その画面を推論します(共有の確認は出ません)。
      場面は学習・評価に使っていない seed から選びます。画面の左上の文字は描画の速さ(fps)と seed です。
      「カメラを自分で動かす」では、Unity の画面の上で左ドラッグで向き、W・A・S・D(矢印キー)で前後左右、Q・E で下・上、
      Shift を押しながらで速く動きます(キーは Unity の画面をクリックしてから効きます)。
    </p>
  </div>
  <div class="source" data-source="youtube">
    <div class="row">
      <input id="yt-url" type="url" value="https://www.youtube.com/watch?v=STAzAlOVP9c" placeholder="YouTube の URL(例: https://www.youtube.com/watch?v=...)">
      <button id="yt-load">埋め込む</button>
    </div>
    <p class="muted small">
      動画は YouTube の公式の埋め込みで再生し、このタブの画面を埋め込みの部分だけ取り込んで推論します(動画のファイルは取ってきません)。
      PC 版の Chrome・Edge だけで動きます。「推論を始める」を押すと共有の確認が出るので、「このタブ」を選んでください。
      結果は埋め込みに重ねず、右に並べて表示します(重ねると、描いた結果も取り込まれてしまうため)。
    </p>
  </div>
  <div class="source" data-source="file" hidden>
    <input id="file" type="file" accept="video/*,image/*">
    <p class="muted small">動画は繰り返し再生しながら推論し、画像は 1 回だけ推論します(画像はスコアの閾値を変えると描き直します)。</p>
  </div>
  <div class="source" data-source="camera" hidden>
    <p class="muted small">「推論を始める」を押すと、カメラの使用の確認が出ます。</p>
  </div>
  <div class="row">
    <button id="start" class="primary">推論を始める</button>
    <button id="stop" disabled>止める</button>
    <span id="status" class="muted small"></span>
  </div>
</section>
<section class="vision-stage">
  <figure>
    <figcaption class="muted small">入力</figcaption>
    <div id="input-view" class="view"></div>
  </figure>
  <figure>
    <figcaption class="muted small">結果 <span id="fps"></span></figcaption>
    <div class="view"><canvas id="output"></canvas></div>
  </figure>
</section>`;

/**
 * 入れ物の中にデモの画面を作り、registry を読んで選択肢を作る(exp のページを開いたときに site/app.js が呼ぶ)。
 * @param {HTMLElement} container 入れ物。
 * @param {string} registryUrl registry(タスク・モデル・Unity のビルドの一覧)の URL。
 */
export async function mount(container, registryUrl) {
  container.classList.add("vision");
  container.innerHTML = MARKUP;
  await init(registryUrl);
  await selfTest();
}

/** 推論・画面の取り込み・Unity を止める(exp のページから離れるときに site/app.js が呼ぶ)。 */
export function unmount() {
  if (state.running) stop();
  cleanupIdle();
  quitUnity();
}

/** registry を読み、選択肢を作る。 */
async function init(registryUrl) {
  state.registry = await (await fetch(registryUrl)).json();
  const taskSel = $("task");
  for (const t of state.registry.tasks) taskSel.add(new Option(t.title, t.id));
  taskSel.onchange = () => selectTask(taskSel.value);
  $("model").onchange = () => selectModel($("model").value);
  $("threshold").oninput = () => { $("threshold-value").textContent = Number($("threshold").value).toFixed(2); };
  document.querySelectorAll(".tab").forEach((b) => { b.onclick = () => selectSource(b.dataset.source); });
  $("yt-load").onclick = loadYouTube;
  $("unity-load").onclick = loadUnity;
  $("unity-next").onclick = () => state.unity?.SendMessage(unityConfig().target, "NextScene");
  $("unity-auto").onchange = () => state.unity?.SendMessage(unityConfig().target, "SetAutoInterval", $("unity-auto").value);
  $("unity-free").onchange = () => {
    const on = $("unity-free").checked;
    if (on) { // 自動で場面を変えると、動かしたカメラも作り直されるので止める
      $("unity-auto").value = "0";
      $("unity-auto").onchange();
    }
    state.unity?.SendMessage(unityConfig().target, "SetFreeCamera", on ? "1" : "0");
    if (on) $("unity-canvas").focus();
  };
  $("start").onclick = start;
  $("stop").onclick = stop;
  selectTask(state.registry.tasks[0].id);
  selectSource("youtube");
}

/** @param {string} id タスクの id。 */
function selectTask(id) {
  state.task = state.registry.tasks.find((t) => t.id === id);
  const sel = $("model");
  sel.innerHTML = "";
  for (const m of state.task.models) sel.add(new Option(m.title, m.id));
  selectModel(state.task.models[0].id);
}

/** @param {string} id モデルの id。 */
function selectModel(id) {
  cleanupIdle(); // 前のモデルの静止画の描き直しを止める
  state.model = state.task.models.find((m) => m.id === id);
  const u = unityConfig();
  $("model-info").textContent = `${state.model.info}(クラス: ${state.model.classes.join(", ")})` +
    (u ? `。Unity の場面: ${u.info}` : "");
  $("threshold").value = state.model.score_threshold;
  $("threshold").oninput();
  // Unity の場面を読み込み済みで、このモデルの場面のビルドが違うなら、読み込み直す(モデルごとに、学習に使った場面のビルドを使う)
  if (state.unity && state.unityBuild !== u?.build_url) {
    if (state.running) stop();
    Promise.resolve(quitUnity()).then(loadUnity); // 前のビルドが止まってから読み込む
  }
}

/**
 * 今のモデルの Unity の場面の設定: registry の unity に、モデルの unity(あれば)を上書きしたもの(exp00010 で足した)。
 * @returns {object|undefined}
 */
function unityConfig() {
  const base = state.registry.unity;
  return base && { ...base, ...(state.model?.unity ?? {}) };
}

/** @param {"youtube"|"file"|"camera"} name 入手先。 */
function selectSource(name) {
  if (state.running) stop();
  cleanupIdle();
  quitUnity(); // 別の入手先にしたら Unity の場面は止める
  state.source = name;
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.source === name));
  document.querySelectorAll(".source").forEach((s) => { s.hidden = s.dataset.source !== name; });
  $("input-view").innerHTML = "";
}

/** YouTube の URL を読み、埋め込みを置く。 */
function loadYouTube() {
  const id = parseYouTubeId($("yt-url").value);
  if (!id) { status("YouTube の URL を読めない"); return; }
  embedYouTube($("input-view"), id);
  status("埋め込みました。再生してから「推論を始める」を押してください");
}

/**
 * Unity の場面(registry(site/vision/<exp>.json) の unity: Web のビルドの場所・名前・SendMessage の宛先)を入力の欄に読み込む(exp00010 で足した)。
 * 読み込み中は、入力の欄の下の状態の表示に進み具合を出す。
 */
function loadUnity() {
  const u = unityConfig();
  if (state.unity || !u) return;
  $("unity-load").disabled = true;
  const view = $("input-view");
  view.innerHTML = '<canvas id="unity-canvas" class="fill" tabindex="-1"></canvas>';
  const canvas = $("unity-canvas");
  canvas.addEventListener("mousedown", () => canvas.focus()); // クリックした後のキーを Unity に渡す
  // 描く解像度は表示の大きさによらず registry の render_size(学習の画像と同じ 1280 × 720)に固定し、表示は欄に合わせて縮める
  // (既定では表示の大きさで描くので、欄が狭いと小さい画像になり、推論の結果もぼやけて見えた)
  if (u.render_size) [canvas.width, canvas.height] = u.render_size;
  const config = {
    dataUrl: `${u.build_url}/${u.name}.data.unityweb`,
    frameworkUrl: `${u.build_url}/${u.name}.framework.js.unityweb`,
    codeUrl: `${u.build_url}/${u.name}.wasm.unityweb`,
    companyName: "rl-experiments", productName: "rl-experiments", productVersion: "1.0",
    // 読み込み直したときに、前のビルドの保存(IndexedDB)から読もうとして失敗することがあったので、保存しない
    cacheControl: () => "no-store",
    matchWebGLToCanvasSize: !u.render_size,
  };
  const launch = () => createUnityInstance($("unity-canvas"), config, (p) => status(`Unity を読み込み中… ${Math.round(p * 100)}%`))
    .then((instance) => {
      state.unity = instance;
      state.unityBuild = u.build_url;
      $("unity-next").disabled = false;
      $("unity-auto").disabled = false;
      $("unity-free").disabled = false;
      instance.SendMessage(u.target, "SetAutoInterval", $("unity-auto").value);
      instance.SendMessage(u.target, "SetFreeCamera", $("unity-free").checked ? "1" : "0");
      status("Unity の場面を読み込みました。「推論を始める」を押してください");
    })
    .catch((e) => { status(`Unity を読み込めませんでした: ${e}`); $("unity-load").disabled = false; });
  if (window.createUnityInstance) { launch(); return; }
  const script = document.createElement("script");
  script.src = `${u.build_url}/${u.name}.loader.js`;
  script.onload = launch;
  script.onerror = () => { status("Unity のローダーを読み込めませんでした"); $("unity-load").disabled = false; };
  document.body.appendChild(script);
}

/**
 * Unity の場面を止める(入手先・場面のビルドの違うモデルに変えたとき)。
 * @returns {Promise|undefined} 止め終わる Promise(読み込んでいなければ undefined)。
 */
function quitUnity() {
  if (!state.unity) return;
  const instance = state.unity;
  state.unity = null;
  $("unity-load").disabled = false;
  $("unity-next").disabled = true;
  $("unity-auto").disabled = true;
  $("unity-free").disabled = true;
  return instance.Quit().catch(() => { /* 既に止まっていてもよい */ });
}

/**
 * 選んでいるモデルのセッションを用意する(読み込み済みなら使い回す)。
 * @returns {Promise<{session: object, backend: string, task: object}>}
 */
async function prepareModel() {
  const q = new URLSearchParams(location.search); // 動作の確かめ用: &onnx={ファイル}・&opt={最適化の段階} で差し替えられる
  const onnx = q.get("onnx") ?? state.model.onnx;
  const key = `${state.model.id}:${$("backend").value}:${onnx}`;
  if (sessions.has(key)) return sessions.get(key);
  const buf = await fetchWithProgress(onnx, (ratio, bytes) => {
    status(`モデルを読み込み中… ${ratio === null ? `${(bytes / 1e6).toFixed(1)}MB` : `${Math.round(ratio * 100)}%`}`);
  });
  const { session, backend } = await createSession(buf, $("backend").value, q.get("opt") ?? "all", status);
  const { createTask } = await import(`./${state.task.module}`);
  const entry = { session, backend, task: createTask(state.model) };
  sessions.set(key, entry);
  return entry;
}

/**
 * 入手先から <video>(静止画のファイルなら <img>)を得る。
 * @returns {Promise<{video?: HTMLVideoElement, image?: HTMLImageElement, stop: () => void}>}
 */
async function openSource() {
  const view = $("input-view");
  if (state.source === "unity") {
    if (!state.unity) throw new Error("先に「Unity の場面を読み込む」を押してください");
    return canvasVideo($("unity-canvas"));
  }
  if (state.source === "youtube") {
    if (!view.querySelector("iframe")) throw new Error("先に YouTube の URL を入れて「埋め込む」を押してください");
    return captureElement(view);
  }
  let src;
  if (state.source === "file") {
    const file = $("file").files[0];
    if (!file) throw new Error("動画か画像のファイルを選んでください");
    src = file.type.startsWith("image/") ? await imageFile(file) : await fileVideo(file);
  } else {
    src = await cameraVideo();
  }
  view.innerHTML = "";
  const el = src.video ?? src.image;
  el.className = "fill";
  view.appendChild(el); // 手元の動画・画像・カメラは入力の欄にそのまま表示する
  return src;
}

/** 推論を始める。 */
async function start() {
  if (state.running) return;
  cleanupIdle();
  $("start").disabled = true;
  try {
    const { session, backend, task } = await prepareModel();
    const src = await openSource();
    state.stopSource = src.stop;
    if (src.image) { // 静止画: 1 回だけ推論する
      await runImage(src.image, session, task);
      status(`推論しました(${backend})。スコアの閾値を変えると描き直します`);
      $("start").disabled = false;
      return;
    }
    state.running = true;
    $("stop").disabled = false;
    status(`推論中(${backend})`);
    // 共有の停止(ブラウザの「共有を停止」)やカメラの切断で映像が終わったら、推論も止める
    src.video.srcObject?.getVideoTracks().forEach((t) => t.addEventListener("ended", () => { if (state.running) stop(); }));
    loop(src.video, session, task);
  } catch (e) {
    console.error(e);
    status(`止まりました: ${e.message ?? e}`);
    $("start").disabled = false;
  }
}

/** 推論を止める。 */
function stop() {
  state.running = false;
  state.stopSource?.();
  state.stopSource = null;
  $("start").disabled = false;
  $("stop").disabled = true;
  $("fps").textContent = "";
  status("止めました");
}

/**
 * 動画に新しいコマが来るまで待つ(同じコマを何度も推論しないため)。止めたときや映像が終わったときは、1 秒で待つのをやめる。
 * requestVideoFrameCallback がないブラウザでは、画面の描き直し 1 回分だけ待つ。
 * @param {HTMLVideoElement} video 動画。
 * @returns {Promise<void>}
 */
function nextFrame(video) {
  return new Promise((resolve) => {
    if (!video.requestVideoFrameCallback) { requestAnimationFrame(() => resolve()); return; }
    const timer = setTimeout(resolve, 1000);
    video.requestVideoFrameCallback(() => { clearTimeout(timer); resolve(); });
  });
}

/**
 * 1 枚(1 コマ)の推論の出力から、検出を作って出力のキャンバスに描く。
 * @param {HTMLCanvasElement} frame 推論に使った 1 コマ。
 * @param {object} result セッションの出力。
 * @param {object} meta 前処理の meta。
 * @param {object} task createTask の返り値。
 * @returns {object[]} 検出の並び。
 */
function render(frame, result, meta, task) {
  const t0 = performance.now();
  const dets = task.postprocess(result, meta, { threshold: Number($("threshold").value) });
  const t1 = performance.now();
  const out = $("output");
  out.width = frame.width; out.height = frame.height;
  const ctx = out.getContext("2d");
  ctx.drawImage(frame, 0, 0);
  task.draw(ctx, dets, meta);
  render.lastTiming = { post: t1 - t0, draw: performance.now() - t1 }; // 後処理と描画の時間(動画のループで段ごとの時間を出すため)
  return dets;
}

/**
 * 静止画を 1 回だけ推論して描く。スコアの閾値を変えたときは、推論をやり直さずに描き直す。
 * @param {HTMLImageElement} image 画像。
 * @param {object} session ONNX Runtime Web のセッション。
 * @param {object} task createTask の返り値。
 */
async function runImage(image, session, task) {
  const frame = document.createElement("canvas");
  frame.width = image.naturalWidth; frame.height = image.naturalHeight;
  frame.getContext("2d").drawImage(image, 0, 0);
  const t0 = performance.now();
  const { feeds, meta } = task.preprocess(frame, frame.width, frame.height);
  const result = await session.run(feeds);
  const dets = render(frame, result, meta, task);
  $("fps").textContent = `(${(performance.now() - t0).toFixed(0)} ms、検出 ${dets.length} 個)`;
  const slider = $("threshold");
  const base = slider.oninput;
  slider.oninput = () => { // 閾値の表示を更新してから、同じ出力で描き直す
    base();
    const n = render(frame, result, meta, task).length;
    $("fps").textContent = `(検出 ${n} 個)`;
  };
  const prev = state.stopSource; // 画像のファイルの後片付け(imageFile の stop)も続けて行う
  state.stopSource = () => { slider.oninput = base; prev?.(); };
}

/** 動いていない入手先(静止画の描き直しなど)の後片付けをする。 */
function cleanupIdle() {
  if (state.running) return;
  state.stopSource?.();
  state.stopSource = null;
}

/**
 * 1 コマずつ推論して描く繰り返し。推論が終わるたびに、その時点の最新の 1 コマを使う(推論より速いコマは飛ばす)。
 * 1 コマの時間を段ごと(取り込み・前処理・推論・後処理・描画・次のコマを待つ時間)に分けて、直近 20 コマの平均を表示する。
 * @param {HTMLVideoElement} video 入力の動画。
 * @param {object} session ONNX Runtime Web のセッション。
 * @param {object} task createTask の返り値。
 * @param {{maxFrames?: number, onDone?: (avg: object) => void}} opts 動作の確かめ用: maxFrames コマで止め、段ごとの平均を onDone に渡す。
 */
async function loop(video, session, task, opts = {}) {
  const frame = document.createElement("canvas"); // 推論に使った 1 コマ(結果はこの 1 コマに重ねる)
  const out = $("output");
  const hist = []; // 直近 20 コマの段ごとの時間(ms)
  let count = 0;
  let waitMs = 0; // 前のコマの後に、次のコマを待った時間
  // 動画のコマが新しく出るたびに、その番号を記録する。推論の間に新しいコマが来ていれば、待たずにすぐ次の推論を始める
  // (推論がコマの間隔より遅いとき)。来ていなければ次のコマを待つ(推論が速いときに、同じコマを何度も推論しないため)
  let latest = 0;
  const watch = () => video.requestVideoFrameCallback((now, m) => { latest = m.presentedFrames; if (state.running) watch(); });
  if (video.requestVideoFrameCallback) watch();
  const avg = () => {
    const a = {};
    for (const k of Object.keys(hist[0] ?? {})) a[k] = hist.reduce((s, x) => s + x[k], 0) / hist.length;
    return a;
  };
  try {
    while (state.running) {
      const w = video.videoWidth, h = video.videoHeight;
      let used = -1; // このコマの番号(推論の後に、新しいコマが来たかを比べる)
      if (video.readyState >= 2 && w && h) {
        used = latest;
        const t0 = performance.now();
        frame.width = w; frame.height = h;
        frame.getContext("2d").drawImage(video, 0, 0, w, h);
        if (count === 0) { // 1 回目: 取り込めているかが分かるよう、推論の前に取り込んだコマをそのまま描く
          out.width = w; out.height = h;
          out.getContext("2d").drawImage(frame, 0, 0);
          status(`取り込み ${w} × ${h}。1 回目の推論中…(WebGPU は初回の準備に時間がかかることがあります)`);
        }
        const tCap = performance.now();
        const { feeds, meta } = task.preprocess(frame, w, h);
        const tPre = performance.now();
        const result = await session.run(feeds);
        const tInf = performance.now();
        const dets = render(frame, result, meta, task);
        const tEnd = performance.now();
        count += 1;
        if (count === 1) status(`推論中(1 回目の推論 ${(tInf - tPre).toFixed(0)} ms)`);
        else { // 1 回目は準備を含むので平均に入れない
          hist.push({ total: tEnd - t0 + waitMs, capture: tCap - t0, pre: tPre - tCap, infer: tInf - tPre,
                      inferWorker: session.lastTiming?.run ?? 0, post: render.lastTiming.post, draw: render.lastTiming.draw,
                      wait: waitMs });
          if (hist.length > 20) hist.shift();
          const a = avg();
          $("fps").textContent = `${(1000 / a.total).toFixed(1)} fps(1 コマ ${a.total.toFixed(0)} ms: 取り込み ${a.capture.toFixed(0)}・`
            + `前処理 ${a.pre.toFixed(0)}・推論 ${a.infer.toFixed(0)}(Worker の中 ${a.inferWorker.toFixed(0)})・後処理 ${a.post.toFixed(0)}・`
            + `描画 ${a.draw.toFixed(0)}・次のコマを待つ ${a.wait.toFixed(0)} ms、検出 ${dets.length} 個)`;
        }
        if (opts.maxFrames && count >= opts.maxFrames) { opts.onDone?.(avg()); break; }
      } else if (count === 0) {
        status(`取り込みの最初のコマを待っています(readyState ${video.readyState}、${w} × ${h})`);
      }
      const tw = performance.now();
      if (!(video.requestVideoFrameCallback && latest > used && used >= 0)) await nextFrame(video); // 新しいコマがなければ待つ
      waitMs = performance.now() - tw;
    }
  } catch (e) { // 繰り返しの中のエラーは、画面とコンソールに出して止める(出さないと「推論中」のまま止まって見える)
    console.error(e);
    stop();
    status(`推論の途中で止まりました: ${e.message ?? e}(詳しくは開発者ツールのコンソール)`);
  }
}

/**
 * 動作の確かめ: URL に ?selftest={画像の場所}(と &model={id}・&backend={auto|webgpu|wasm}・&repeat={回数})があれば、その画像で推論し、
 * かかった時間・検出の数・エラーを #status に書く(ブラウザを外から動かして結果を読むため)。
 */
async function selfTest() {
  const q = new URLSearchParams(location.search);
  if (q.has("selftestvideo")) return selfTestVideo(q);
  if (!q.has("selftest")) return;
  try {
    if (q.get("model")) { $("model").value = q.get("model"); selectModel(q.get("model")); }
    if (q.get("backend")) $("backend").value = q.get("backend");
    const image = new Image();
    image.src = q.get("selftest");
    await image.decode();
    const t0 = performance.now();
    const { session, backend, task } = await prepareModel();
    const t1 = performance.now();
    const frame = document.createElement("canvas");
    frame.width = image.naturalWidth; frame.height = image.naturalHeight;
    frame.getContext("2d").drawImage(image, 0, 0);
    const { feeds, meta } = task.preprocess(frame, frame.width, frame.height);
    const result = await session.run(feeds);
    const t2 = performance.now();
    const result2 = await session.run(task.preprocess(frame, frame.width, frame.height).feeds);
    const t3 = performance.now();
    // &repeat=N: さらに N 回推論して、推論の時間(前処理を含まない)の中央値を出す(速さを比べるため)
    const times = [], detail = [];
    for (let i = 0; i < Number(q.get("repeat") ?? 0); i++) {
      const f = task.preprocess(frame, frame.width, frame.height).feeds;
      const s = performance.now();
      await session.run(f);
      const total = performance.now() - s;
      times.push(total);
      const w = session.lastTiming ?? {};  // Worker の中の推論そのもの(run)と、出力を写す時間(copy)
      detail.push(`${total.toFixed(0)}(${(w.run ?? 0).toFixed(0)}+${(w.copy ?? 0).toFixed(0)})`);
    }
    if (detail.length) console.log(`SELFTEST TIMES ${detail.join(" ")}`);  // 回ごとの 全体(推論 + 写す) ms
    times.sort((a, b) => a - b);
    const median = times.length ? ` median=${times[Math.floor(times.length / 2)].toFixed(0)}ms(n=${times.length})` : "";
    if (q.has("raw")) { // 出力の形が違うモデル(確かめ用の小さいモデルなど)は、時間と出力の名前だけを書く
      status(`SELFTEST OK backend=${backend} load=${(t1 - t0).toFixed(0)}ms run1=${(t2 - t1).toFixed(0)}ms `
        + `run2=${(t3 - t2).toFixed(0)}ms${median} outputs=${Object.keys(result2).join(",")}`);
      return;
    }
    const dets = render(frame, result2, meta, task);
    status(`SELFTEST OK backend=${backend} load=${(t1 - t0).toFixed(0)}ms run1=${(t2 - t1).toFixed(0)}ms `
      + `run2=${(t3 - t2).toFixed(0)}ms${median} dets=${dets.length} `
      + dets.slice(0, 5).map((d) => `${state.model.classes[d.label]}:${d.score.toFixed(2)}`).join(","));
    void result;
  } catch (e) {
    console.error(e);
    status(`SELFTEST ERROR ${e.message ?? e}`);
  }
}

/**
 * 動作の確かめ(動画): URL に ?selftestvideo={動画の場所}(と &frames={コマ数}・&model・&backend)があれば、その動画を繰り返し再生しながら
 * 実際の推論の繰り返し(loop)を frames コマだけ動かし、段ごとの時間の平均を #status に書く。
 * @param {URLSearchParams} q ページの URL の引数。
 */
async function selfTestVideo(q) {
  try {
    if (q.get("model")) { $("model").value = q.get("model"); selectModel(q.get("model")); }
    if (q.get("backend")) $("backend").value = q.get("backend");
    const video = document.createElement("video");
    video.muted = true; video.loop = true; video.playsInline = true;
    video.src = q.get("selftestvideo");
    $("input-view").replaceChildren(video); // 実際の使い方と同じく、入力の動画を画面に出しておく
    await video.play();
    const { session, backend, task } = await prepareModel();
    state.running = true;
    await loop(video, session, task, {
      maxFrames: Number(q.get("frames") ?? 30),
      onDone: (a) => status(`SELFTEST VIDEO OK backend=${backend} `
        + Object.entries(a).map(([k, v]) => `${k}=${v.toFixed(0)}`).join(" ")),
    });
    state.running = false;
  } catch (e) {
    console.error(e);
    status(`SELFTEST ERROR ${e.message ?? e}`);
  }
}
