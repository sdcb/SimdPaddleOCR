// Shared helpers for the mode scripts in /modes. Each mode registers itself with
//   OcrUi.register(name, { title, endpoint, sample, fields(settings), render(view) })
// fields() returns the form fields as [name, value] pairs (also used for the curl example);
// render(view) draws on view.ctx and fills view.result.
(function (global) {
  const modes = {};

  function register(name, mode) {
    modes[name] = { name, ...mode };
  }

  function el(tag, props, ...children) {
    const node = document.createElement(tag);
    if (props) {
      for (const [key, value] of Object.entries(props)) {
        if (value == null) continue;
        if (key === "className") node.className = value;
        else if (key === "text") node.textContent = value;
        else node.setAttribute(key, value);
      }
    }
    for (const child of children) {
      if (child == null) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  // The table HTML is built from OCR text, so rebuild it from table tags only instead of using innerHTML.
  const TABLE_TAGS = new Set(["TABLE", "THEAD", "TBODY", "TR", "TD", "TH"]);
  function tableFragment(html) {
    const parsed = new DOMParser().parseFromString(html || "", "text/html");
    const fragment = document.createDocumentFragment();
    (function copy(source, target) {
      for (const child of source.childNodes) {
        if (child.nodeType === Node.TEXT_NODE) {
          target.append(document.createTextNode(child.textContent));
        } else if (child.nodeType === Node.ELEMENT_NODE) {
          if (child.tagName === "SCRIPT" || child.tagName === "STYLE") continue;
          if (!TABLE_TAGS.has(child.tagName)) {
            copy(child, target);
            continue;
          }
          const clean = document.createElement(child.tagName);
          for (const attr of ["colspan", "rowspan"]) {
            const value = child.getAttribute(attr);
            if (value && /^\d{1,3}$/.test(value)) clean.setAttribute(attr, value);
          }
          target.append(clean);
          copy(child, clean);
        }
      }
    })(parsed.body, fragment);
    const wrap = el("div", { className: "table-wrap" });
    wrap.append(fragment);
    return wrap;
  }

  const KIND_COLORS = {
    text: "#2f6eaf",
    title: "#8e44ad",
    table: "#1e8449",
    seal: "#c0392b",
    skipped: "#7f8c8d",
  };

  function regionColor(region) {
    if (region.kind === "text" && /title/.test(region.label)) return KIND_COLORS.title;
    return KIND_COLORS[region.kind] || KIND_COLORS.text;
  }

  function percent(score) {
    return `${(score * 100).toFixed(1)}%`;
  }

  function rectToPolygon(box) {
    const [x1, y1, x2, y2] = box;
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
  }

  global.OcrUi = { modes, register, el, tableFragment, regionColor, percent, rectToPolygon, KIND_COLORS };
})(window);
