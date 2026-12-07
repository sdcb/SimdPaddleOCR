const { modes, el } = OcrUi;

const $ = (selector) => document.querySelector(selector);
const fileInput = $("#file");
const sampleButton = $("#sample");
const rotateButton = $("#rotate");
const fileName = $("#fileName");
const runButton = $("#run");
const canvas = $("#canvas");
const placeholder = $("#placeholder");
const drop = $("#drop");
const resultBox = $("#result");
const resultTitle = $("#resultTitle");
const curl = $("#curl");
const status = $("#status");
const ctx = canvas.getContext("2d", { willReadFrequently: true });

const LANGUAGE_NAMES = {
  korean: "韩文（PP-OCRv5）",
  eslav: "俄 / 白俄 / 乌克兰文（PP-OCRv5）",
  cyrillic: "西里尔文字（PP-OCRv5）",
  arabic: "阿拉伯文等（PP-OCRv5）",
  th: "泰文（PP-OCRv5）",
  el: "希腊文（PP-OCRv5）",
  devanagari: "天城文（PP-OCRv5）",
  ta: "泰米尔文（PP-OCRv5）",
  te: "泰卢固文（PP-OCRv5）",
  latin: "拉丁文字（PP-OCRv5）",
  en: "英文（PP-OCRv5）",
};

const state = {
  mode: "ocr",
  file: null,
  baseName: "",
  manualRotation: 0,
  image: null,
  imageUrl: null,
  processed: null,
  data: null,
  dataMode: null,
  backend: "",
  busy: false,
};

function settings() {
  return {
    model: $("#model").value,
    language: $("#language").value,
    preset: $("#preset").value,
    allowed: $("#allowed").value,
    blocked: $("#blocked").value,
    documentOrientation: $("#documentOrientation").checked,
    unwarp: $("#unwarpPage").checked,
    readTables: $("#readTables").checked,
    readSeals: $("#readSeals").checked,
    showCharacters: $("#showCharacters").checked,
    showOriginal: $("#showOriginal").checked,
  };
}

function setStatus(text, isError = false) {
  status.textContent = text;
  status.classList.toggle("error", isError);
}

function setBusy(busy) {
  state.busy = busy;
  runButton.disabled = busy || !state.file;
  rotateButton.disabled = busy || !state.image;
  sampleButton.disabled = busy;
  fileInput.disabled = busy;
  document.querySelectorAll("#tabs button").forEach((b) => { b.disabled = busy; });
}

function currentMode() {
  return modes[state.mode];
}

function selectMode(name, { keepResult = false } = {}) {
  if (!modes[name]) name = "ocr";
  state.mode = name;
  document.querySelectorAll("#tabs button").forEach((b) => {
    const active = b.dataset.mode === name;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll("#settings [data-modes]").forEach((node) => {
    const visible = node.dataset.modes.split(" ").includes(name)
      && !(node.id === "allowed" && $("#preset").value !== "custom");
    node.hidden = !visible;
  });
  resultTitle.textContent = currentMode().title;
  runButton.textContent = `运行${currentMode().title}`;
  if (location.hash !== `#${name}`) history.replaceState(null, "", `#${name}`);
  if (!keepResult) {
    state.data = null;
    state.processed = null;
    resultBox.replaceChildren(el("p", { className: "muted", text: currentMode().hint || "结果会显示在这里" }));
  }
  redraw();
  updateCurl();
}

function formFields() {
  return currentMode().fields(settings()).filter(([, value]) => value !== undefined && value !== null && value !== "");
}

function shellQuote(value) {
  return `"${String(value).replace(/(["\\$`])/g, "\\$1")}"`;
}

function updateCurl() {
  const lines = [`curl -X POST ${location.origin}${currentMode().endpoint}`, `  -F "file=@image.jpg"`];
  for (const [name, value] of formFields()) {
    lines.push(`  ${/Characters$/.test(name) ? "--form-string" : "-F"} ${shellQuote(`${name}=${value}`)}`);
  }
  curl.textContent = lines.join(" \\\n") + "\n\n# 其它接口见 " + `${location.origin}/scalar`;
}

function drawImage(image) {
  const w = image.naturalWidth || image.width;
  const h = image.naturalHeight || image.height;
  canvas.width = w;
  canvas.height = h;
  ctx.drawImage(image, 0, 0);
}

function redraw() {
  if (!state.image) return;
  canvas.hidden = false;
  placeholder.hidden = true;
  const mode = currentMode();
  if (!state.data || state.dataMode !== state.mode) {
    drawImage(state.image);
    return;
  }
  mode.render({
    ctx,
    canvas,
    image: state.image,
    processed: state.processed,
    data: state.data,
    settings: settings(),
    result: resultBox,
    drawImage,
  });
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = () => reject(new Error("无法加载图片"));
    image.src = src;
  });
}

async function loadFile(file, name, resetRotation = true) {
  state.file = file;
  state.data = null;
  state.processed = null;
  if (resetRotation) {
    state.baseName = name || file.name || "image";
    state.manualRotation = 0;
  }
  fileName.value = state.manualRotation
    ? `${state.baseName}（已旋转 ${state.manualRotation}°）`
    : state.baseName;
  if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  state.imageUrl = URL.createObjectURL(file);
  state.image = await loadImage(state.imageUrl);
  resultBox.replaceChildren(el("p", { className: "muted", text: "点击“运行”查看结果" }));
  setBusy(false);
  redraw();
  setStatus(`图片：${fileName.value}    ${state.image.naturalWidth}×${state.image.naturalHeight}`);
}

async function rotateCurrentImage() {
  if (!state.image) return;
  setBusy(true);
  try {
    const srcW = state.image.naturalWidth;
    const srcH = state.image.naturalHeight;
    const offscreen = document.createElement("canvas");
    offscreen.width = srcH;
    offscreen.height = srcW;
    const offCtx = offscreen.getContext("2d");
    offCtx.translate(srcH, 0);
    offCtx.rotate(Math.PI / 2);
    offCtx.drawImage(state.image, 0, 0);
    const blob = await new Promise((resolve, reject) => {
      offscreen.toBlob((b) => (b ? resolve(b) : reject(new Error("旋转图片失败"))), "image/jpeg", 0.95);
    });
    state.manualRotation = (state.manualRotation + 90) % 360;
    const rotatedName = state.baseName.replace(/\.[^.]+$/, "") + ".jpg";
    await loadFile(new File([blob], rotatedName, { type: "image/jpeg" }), rotatedName, false);
  } catch (err) {
    setStatus(err.message || "旋转图片失败", true);
  } finally {
    setBusy(false);
  }
}

function timingText(elapsed) {
  if (!elapsed) return "";
  const names = {
    decode: "解码", orientation: "方向", unwarp: "展平", layout: "版面",
    regions: "区域识别", ocr: "OCR", inference: "推理",
  };
  const parts = Object.keys(names)
    .filter((key) => typeof elapsed[key] === "number")
    .map((key) => `${names[key]} ${elapsed[key].toFixed(1)} ms`);
  return `总耗时 ${elapsed.total.toFixed(1)} ms（${parts.join("，")}）`;
}

async function run() {
  if (!state.file) return;
  const mode = currentMode();
  const form = new FormData();
  form.append("file", state.file, state.file.name || "image.jpg");
  for (const [name, value] of formFields()) form.append(name, value);

  setBusy(true);
  setStatus(`正在运行${mode.title}…（首次调用需要加载模型）`);
  try {
    const response = await fetch(mode.endpoint, { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
    const processedDto = data.processedImage || data.image;
    state.processed = processedDto ? await loadImage(`data:${processedDto.contentType};base64,${processedDto.base64}`) : null;
    state.data = data;
    state.dataMode = state.mode;
    $("#showOriginal").checked = false;
    redraw();
    const summary = mode.summary ? mode.summary(data) : "";
    const facts = [
      summary,
      timingText(data.elapsedMs),
      data.model ? `模型 ${data.model}${data.language ? ` + ${data.language}` : ""}` : "",
      state.backend ? `后端 ${state.backend}` : "",
      data.buildConfiguration,
    ].filter(Boolean);
    setStatus(`完成：${facts.join(" · ")}`);
  } catch (err) {
    setStatus(err.message || "运行失败", true);
    resultBox.replaceChildren(el("p", { className: "error", text: err.message || "运行失败" }));
  } finally {
    setBusy(false);
  }
}

async function loadSample() {
  const sample = currentMode().sample;
  setBusy(true);
  setStatus(`正在加载示例图 ${sample}…`);
  try {
    const response = await fetch(sample);
    if (!response.ok) throw new Error(`示例图 ${sample} 不存在`);
    const blob = await response.blob();
    const name = sample.split("/").pop();
    await loadFile(new File([blob], name, { type: blob.type || "image/jpeg" }), name);
  } catch (err) {
    setStatus(err.message, true);
  } finally {
    setBusy(false);
  }
}

async function loadServerInfo() {
  try {
    const models = await (await fetch("/api/ocr/models")).json();
    const select = $("#language");
    for (const code of models.languages || []) {
      select.append(el("option", { value: code, text: LANGUAGE_NAMES[code] || code }));
    }
    if (models.default) $("#model").value = models.default;
  } catch { /* API key protected or offline: keep the defaults */ }
  try {
    const health = await (await fetch("/health")).json();
    state.backend = health.backend || "";
  } catch { /* ignore */ }
  updateCurl();
}

fileInput.addEventListener("change", async () => {
  const file = fileInput.files?.[0];
  if (file) await loadFile(file);
});
sampleButton.addEventListener("click", loadSample);
rotateButton.addEventListener("click", rotateCurrentImage);
runButton.addEventListener("click", run);
document.querySelectorAll("#tabs button").forEach((b) =>
  b.addEventListener("click", () => selectMode(b.dataset.mode)));
$("#preset").addEventListener("change", () => selectMode(state.mode, { keepResult: true }));
document.querySelectorAll("#settings select, #settings input").forEach((node) =>
  node.addEventListener(node.type === "text" ? "input" : "change", updateCurl));
["#showOriginal", "#showCharacters"].forEach((id) => $(id).addEventListener("change", redraw));

["dragenter", "dragover"].forEach((eventName) => {
  drop.addEventListener(eventName, (event) => {
    event.preventDefault();
    drop.classList.add("drag");
  });
});
["dragleave", "drop"].forEach((eventName) => {
  drop.addEventListener(eventName, (event) => {
    event.preventDefault();
    drop.classList.remove("drag");
  });
});
drop.addEventListener("drop", async (event) => {
  const file = event.dataTransfer?.files?.[0];
  if (file) await loadFile(file);
});
window.addEventListener("hashchange", () => selectMode(location.hash.slice(1)));

selectMode(location.hash.slice(1) || "ocr");
loadServerInfo();
