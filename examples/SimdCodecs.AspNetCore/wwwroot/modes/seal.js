// 印章: POST /api/ocr/seal
OcrUi.register("seal", {
  title: "印章识别",
  endpoint: "/api/ocr/seal",
  sample: "/samples/seal.png",
  hint: "检测圆形 / 椭圆形印章上的弧形文字，拉直后识别。建议用 medium 模型。",
  fields(s) {
    return [["model", s.model]];
  },
  summary(data) {
    return `${data.lines.length} 段印章文字`;
  },
  render(view) {
    const { data, settings } = view;
    view.drawImage(view.image);
    if (!settings.showOriginal) {
      OcrOverlay.drawShapes(view.ctx, data.lines.map((l, i) => ({
        // Blue: seals are red, a red outline would vanish.
        points: l.polygon, color: "#1f6feb", fillAlpha: 0.18, label: `${i + 1}`,
      })));
    }
    view.result.replaceChildren(OcrUi.el("ol", { className: "lines" },
      ...data.lines.map((l) => OcrUi.el("li", null,
        OcrUi.el("span", { text: l.text || "（空）" }),
        OcrUi.el("small", { text: ` 识别 ${OcrUi.percent(l.score)} · 检测 ${OcrUi.percent(l.detectionScore)}` })))));
  },
});
