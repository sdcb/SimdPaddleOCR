// 表格: POST /api/ocr/table (one table crop)
OcrUi.register("table", {
  title: "表格识别",
  endpoint: "/api/ocr/table",
  sample: "/samples/table-wired.jpg",
  hint: "输入一张表格裁剪图：分类有线 / 无线表、识别结构、填入 OCR 文字，输出 HTML。整页文档请用“文档解析”。",
  fields(s) {
    return [["model", s.model]];
  },
  summary(data) {
    return `${data.type === "Wired" ? "有线表" : "无线表"}（${OcrUi.percent(data.typeScore)}），${data.cells.length} 个单元格，${data.ocrLines} 行文字`;
  },
  render(view) {
    const { data, settings } = view;
    view.drawImage(view.image);
    if (!settings.showOriginal) {
      OcrOverlay.drawShapes(view.ctx, data.cells.map((c) => ({
        points: OcrUi.rectToPolygon(c.box), color: OcrUi.KIND_COLORS.table, fillAlpha: 0.06,
      })));
    }
    const source = OcrUi.el("details", null, OcrUi.el("summary", { text: "HTML 源码" }),
      OcrUi.el("pre", { text: data.html }));
    view.result.replaceChildren(OcrUi.tableFragment(data.html), source);
  },
});
