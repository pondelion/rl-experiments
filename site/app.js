// 実験のページ: site/manifest.json(環境の系列 → exp の一覧)を読み、左に一覧、右に選んだ exp の中身を出す。
// Unity の exp は、Hugging Face に置いた Web 向けのビルドを読み込み、学習した方策で動く場面をそのまま表示する。
// 画像のモデルの exp(manifest の vision があるもの)は、そのモデルで Unity の場面・YouTube などを推論するデモ(site/vision/)を出す。
// 新しい exp は manifest.json に 1 項目足すだけで表示される。
"use strict";

const state = { manifest: null, unity: null, vision: null };
const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

function findExp(seriesId, expId) {
  const series = state.manifest.series.find((s) => s.id === seriesId);
  return series ? { series, exp: series.exps.find((e) => e.id === expId) } : {};
}

function renderNav(route) {
  const html = state.manifest.series.map((s) =>
    `<h2>${esc(s.title)}</h2><a class="base${route.series === s.id && !route.exp ? " active" : ""}" href="#${s.id}">概要</a>` +
    s.exps.map((e) =>
      `<a class="exp${route.series === s.id && route.exp === e.id ? " active" : ""}" href="#${s.id}/${e.id}">${esc(e.id)}</a>`).join("")).join("");
  $("#nav").innerHTML = `<a class="${route.series ? "" : "active"}" href="#">トップ</a>` + html;
}

function expCards(series) {
  return `<div class="cards">` + series.exps.map((e) =>
    `<a class="card" href="#${series.id}/${e.id}">` +
    (e.thumbnail ? `<img class="thumb" src="${esc(e.thumbnail)}" alt="" loading="lazy">` : "") +
    `<h3>${esc(e.title)}</h3><p>${esc(e.summary)}</p></a>`).join("") + `</div>`;
}

function renderHome() {
  const m = state.manifest;
  $("#main").innerHTML = `<h1>${esc(m.title)}</h1><p class="lead">${esc(m.description)}</p>` +
    m.series.map((s) => `<h2>${esc(s.title)}</h2><p class="lead">${esc(s.summary)}</p>` + expCards(s)).join("");
}

function renderSeries(series) {
  $("#main").innerHTML = `<h1>${esc(series.title)}</h1><p class="lead">${esc(series.summary)}</p>` +
    `<p class="links"><a href="${state.manifest.repo_url}/tree/main/${series.dir}">README(GitHub)</a></p>` + expCards(series);
}

// 方策の切り替えのボタン。group(例: 学習したモデル / 手動)ごとに 1 行にまとめ、detail(成績など)を小さく添える。
// group がなければ「動かし方」の 1 行にする
function policyButtons(policies) {
  const groups = [];
  policies.forEach((p, i) => {
    const name = p.group || "動かし方";
    let g = groups.find((x) => x.name === name);
    if (!g) groups.push((g = { name, items: [] }));
    g.items.push(`<button class="policy${i === 0 ? " active" : ""}" data-policy="${esc(p.id)}" disabled>` +
      `${esc(p.label)}${p.detail ? `<span class="detail">${esc(p.detail)}</span>` : ""}</button>`);
  });
  return groups.map((g) => `<div class="row policies"><span class="muted small group">${esc(g.name)}:</span>` +
    g.items.join("") + `</div>`).join("");
}

// 2 列の表(項目・内容)
function kvTable(rows) {
  return `<div class="table-wrap"><table><tbody>` +
    rows.map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`).join("") + `</tbody></table></div>`;
}

function resultsTable(r) {
  return `<div class="table-wrap"><table><thead><tr>${r.columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>` +
    r.rows.map((row) => `<tr>${row.map((v, i) => `<td${i ? ' class="num"' : ""}>${esc(v)}</td>`).join("")}</tr>`).join("") +
    `</tbody></table></div>` + (r.note ? `<p class="muted small">${esc(r.note)}</p>` : "");
}

function renderExp(series, exp) {
  const u = exp.unity;
  $("#main").innerHTML = `<h1>${esc(exp.title)}</h1><p class="lead">${esc(exp.summary)}</p>` +
    `<p class="links"><a href="${state.manifest.repo_url}/tree/main/${exp.dir}">README(GitHub)</a></p>` +
    (u ? `<h2>動かす</h2><p class="muted small">${esc(u.note)}</p>` +
      `<section class="player">` +
      // 読み込む前は、サムネイル(場面の 1 コマ)を背景に出しておく
      `<div class="stage${exp.thumbnail ? " has-thumb" : ""}" style="aspect-ratio:${u.aspect}` +
      (exp.thumbnail ? `;background:#000 url('${esc(exp.thumbnail)}') center/cover` : "") +
      `"><canvas id="unity-canvas" tabindex="-1"></canvas>` +
      `<div class="overlay"><button id="unity-start" class="primary">読み込んで動かす(${u.size_mb} MB)</button>` +
      `<div class="progress" hidden><div class="bar"></div></div><p id="unity-status" class="muted small"></p></div></div>` +
      (u.policies ? policyButtons(u.policies) : "") +
      `<div class="row"><button id="unity-fullscreen" disabled>全画面</button>` +
      `<span class="muted small">Unity の Web 向けのビルドと方策(ONNX)は Hugging Face から読み込みます。</span></div>` +
      `</section>` : "") +
    (exp.vision ? `<h2>動かす</h2><p class="muted small">${esc(exp.vision.note)}</p><div id="vision"></div>` : "") +
    (exp.task ? `<h2>環境と課題</h2>` + kvTable(exp.task) : "") +
    (exp.results ? `<h2>結果</h2>` + resultsTable(exp.results) : "");
  if (u) $("#unity-start").addEventListener("click", () => startUnity(u));
  if (exp.vision) mountVision(exp.vision.registry);
}

// 画像のモデルのデモ(Unity の場面・YouTube・手元の動画・カメラを推論する。site/vision/app.js)を #vision に作る
async function mountVision(registry) {
  try {
    state.vision = await import("./vision/app.js");
    await state.vision.mount($("#vision"), registry);
  } catch (err) {
    $("#vision").innerHTML = `<p class="muted">デモを読み込めませんでした: ${esc(err.message ?? err)}</p>`;
  }
}

// Unity のローダー(web.loader.js)を読み込み、canvas に場面を作る。ページを移るときは quitUnity で止める
function startUnity(u) {
  const overlay = $(".overlay");
  const progress = overlay.querySelector(".progress");
  const bar = overlay.querySelector(".bar");
  const status = $("#unity-status");
  $("#unity-start").hidden = true;
  progress.hidden = false;
  status.textContent = "読み込み中…";

  const config = {
    dataUrl: `${u.build_url}/${u.name}.data.unityweb`,
    frameworkUrl: `${u.build_url}/${u.name}.framework.js.unityweb`,
    codeUrl: `${u.build_url}/${u.name}.wasm.unityweb`,
    streamingAssetsUrl: "StreamingAssets",
    companyName: "rl-experiments",
    productName: "rl-experiments",
    productVersion: "1.0",
  };
  const launch = () => createUnityInstance($("#unity-canvas"), config, (p) => {
    bar.style.width = `${Math.round(p * 100)}%`;
  }).then((instance) => {
    state.unity = instance;
    overlay.hidden = true;
    const fs = $("#unity-fullscreen");
    fs.disabled = false;
    fs.onclick = () => instance.SetFullscreen(1);
    // 方策の切り替え: 場面の u.policy_target(GameObject の名前)の SetPolicy に名前を送る
    document.querySelectorAll("button.policy").forEach((b) => {
      b.disabled = false;
      b.onclick = () => {
        instance.SendMessage(u.policy_target, "SetPolicy", b.dataset.policy);
        document.querySelectorAll("button.policy").forEach((x) => x.classList.toggle("active", x === b));
        $("#unity-canvas").focus(); // キーボードの入力を Unity に渡す
      };
    });
  }).catch((err) => {
    progress.hidden = true;
    status.textContent = `読み込めませんでした: ${err}`;
  });

  if (u.depth_model) startDepthModel(u.depth_model);
  if (window.createUnityInstance) return launch();
  const script = document.createElement("script");
  script.src = `${u.build_url}/${u.name}.loader.js`;
  script.onload = launch;
  script.onerror = () => { status.textContent = "ローダーを読み込めませんでした"; };
  document.body.appendChild(script);
}

// exp00011: Unity の場面が撮った RGB から深度を推定する(INT8 の ONNX を ONNX Runtime Web で動かす。exp00010 の vision と同じ Worker)。
// Unity の側(NbvDepth.jslib)は window.rlDepth の status(0: 無い、1: 準備中、2: 使える、3: 失敗)を見て、run(rgb) を呼ぶ。
// rgb は (256, 256, 3) uint8(行は下から)、返すのは物の外を 0 にした深度 (256, 256) float32 [m](行は下から)。
function startDepthModel(url) {
  if (window.rlDepth) return;
  const depth = { status: 1, backend: null, session: null };
  window.rlDepth = depth;
  depth.run = async (rgb) => {
    const out = await depth.session.run({ rgb: { type: "uint8", data: rgb, dims: [256, 256, 3] } });
    return out.depth.data;
  };
  (async () => {
    const { fetchWithProgress, createSession } = await import("./vision/lib/runtime.js");
    const model = await fetchWithProgress(url, () => {});
    const { session, backend } = await createSession(model, "auto", "all", (t) => console.log(t));
    depth.session = session;
    depth.backend = backend;
    depth.status = 2;
    console.log(`depth model ready: ${backend}`);
  })().catch((err) => {
    depth.status = 3;
    console.error("depth model failed", err);
  });
}

function quitUnity() {
  if (!state.unity) return;
  const instance = state.unity;
  state.unity = null;
  instance.Quit().catch(() => { /* 既に止まっていても次の表示はできる */ });
}

function route() {
  const [series, exp] = location.hash.replace(/^#/, "").split("/");
  return { series: series || null, exp: exp || null };
}

function render() {
  quitUnity();
  state.vision?.unmount();
  const r = route();
  renderNav(r);
  const { series, exp } = findExp(r.series, r.exp);
  if (exp) renderExp(series, exp);
  else if (series) renderSeries(series);
  else renderHome();
  $("#nav").classList.remove("open");
  window.scrollTo(0, 0);
}

async function main() {
  const res = await fetch("site/manifest.json");
  state.manifest = await res.json();
  $(".nav-toggle").addEventListener("click", () => {
    const open = $("#nav").classList.toggle("open");
    $(".nav-toggle").setAttribute("aria-expanded", String(open));
  });
  window.addEventListener("hashchange", render);
  render();
}

main().catch((err) => { $("#main").innerHTML = `<p class="muted">読み込めませんでした: ${esc(err.message)}</p>`; });
