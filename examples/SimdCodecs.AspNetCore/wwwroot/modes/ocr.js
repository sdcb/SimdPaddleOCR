// 通用 OCR: POST /api/ocr
OcrUi.register("ocr", {
  title: "通用 OCR",
  endpoint: "/api/ocr",
  sample: "/sample.jpg",
  hint: "整页检测 + 识别。可选语种、字符白名单 / 黑名单、方向校正和展平。",
  fields(s) {
    const fields = [["model", s.model], ["language", s.language], ["characters", "true"]];
    if (s.documentOrientation) fields.push(["documentOrientation", "true"]);
    if (s.unwarp) fields.push(["unwarp", "true"]);
    if (s.preset === "custom") fields.push(["allowedCharacters", s.allowed]);
    else if (s.preset) fields.push(["characterPreset", s.preset]);
    fields.push(["blockedCharacters", s.blocked]);
    return fields;
  },
  summary(data) {
    const ori = data.documentOrientation;
    const oriText = ori ? `整页方向 ${ori.orientationDegrees}°（${OcrUi.percent(ori.score)}）` : "";
    return [oriText, data.processedImage ? "已展平" : "", `${data.lines.length} 行`].filter(Boolean).join("，");
  },
  render(view) {
    const { ctx, data, settings } = view;
    if (view.processed) {
      // Unwarped: boxes are relative to the processed page.
      OcrOverlay.draw(ctx, settings.showOriginal ? view.image : view.processed, settings.showOriginal ? [] : data.lines, {
        showCharacters: settings.showCharacters,
      });
    } else {
      OcrOverlay.draw(ctx, view.image, data.lines, {
        showOriginal: settings.showOriginal,
        showCharacters: settings.showCharacters,
        rotationDegrees: data.documentOrientation?.orientationDegrees ?? 0,
      });
    }
    const text = OcrUi.el("textarea", { readonly: "", className: "text-output" });
    text.value = data.text || "";
    const list = OcrUi.el("ol", { className: "lines" },
      ...data.lines.map((line) => OcrUi.el("li", null,
        OcrUi.el("span", { text: line.text }),
        OcrUi.el("small", { text: ` ${OcrUi.percent(line.recognitionScore)}` }))));
    view.result.replaceChildren(text, OcrUi.el("details", null, OcrUi.el("summary", { text: "逐行置信度" }), list));
  },
});
