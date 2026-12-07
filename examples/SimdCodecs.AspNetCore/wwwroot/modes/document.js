// 文档解析: POST /api/document
OcrUi.register("document", {
  title: "文档解析",
  endpoint: "/api/document",
  sample: "/samples/layout.jpg",
  hint: "版面分析后按区域识别：正文 OCR、表格输出 HTML、印章识别，结果按阅读顺序排列。",
  fields(s) {
    const fields = [["model", s.model], ["language", s.language]];
    if (s.documentOrientation) fields.push(["documentOrientation", "true"]);
    if (s.unwarp) fields.push(["unwarp", "true"]);
    if (!s.readTables) fields.push(["table", "false"]);
    if (!s.readSeals) fields.push(["seal", "false"]);
    return fields;
  },
  summary(data) {
    const counts = {};
    for (const r of data.regions) counts[r.kind] = (counts[r.kind] || 0) + 1;
    const names = { text: "文字", table: "表格", seal: "印章", skipped: "跳过" };
    const ori = data.documentOrientation;
    return [
      ori && ori.orientationDegrees ? `已扶正 ${ori.orientationDegrees}°` : "",
      `${data.regions.length} 个区域（${Object.entries(counts).map(([k, n]) => `${names[k] || k} ${n}`).join("、")}）`,
      data.correction.kind !== "none" ? `区域矫正 ${data.correction.kind}` : "",
    ].filter(Boolean).join("，");
  },
  render(view) {
    const { data, settings } = view;
    const { el } = OcrUi;
    view.drawImage(settings.showOriginal ? view.image : (view.processed || view.image));
    if (!settings.showOriginal) {
      OcrOverlay.drawShapes(view.ctx, data.regions.map((r) => ({
        points: r.polygon?.length ? r.polygon : OcrUi.rectToPolygon(r.box),
        color: OcrUi.regionColor(r),
        label: `${r.order ?? "-"} ${r.label}`,
      })));
    }
    const cards = data.regions.map((r) => {
      const body = [];
      if (r.kind === "table" && r.table) {
        body.push(el("p", { className: "muted", text: `${r.table.type === "Wired" ? "有线表" : "无线表"} ${OcrUi.percent(r.table.typeScore)} · ${r.table.cells.length} 个单元格` }));
        body.push(OcrUi.tableFragment(r.table.html));
      } else if (r.kind === "seal" && r.seal) {
        body.push(el("ul", null, ...r.seal.map((l) => el("li", { text: `${l.text}（${OcrUi.percent(l.score)}）` }))));
      } else if (r.text) {
        body.push(el("p", { className: "region-text", text: r.text }));
      } else {
        body.push(el("p", { className: "muted", text: r.kind === "skipped" ? "不识别（图片 / 图表 / 公式）" : "（无文字）" }));
      }
      const head = el("div", { className: "region-head" },
        el("span", { className: "badge", style: `background:${OcrUi.regionColor(r)}`, text: r.order ?? "-" }),
        el("b", { text: r.label }),
        el("small", { text: ` ${OcrUi.percent(r.score)}` }));
      return el("section", { className: "region" }, head, ...body);
    });
    const all = el("textarea", { readonly: "", className: "text-output" });
    all.value = data.text || "";
    view.result.replaceChildren(el("details", null, el("summary", { text: "全部文字" }), all), ...cards);
  },
});
