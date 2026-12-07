// 文档展平: POST /api/ocr/unwarp (format=json)
OcrUi.register("unwarp", {
  title: "文档展平",
  endpoint: "/api/ocr/unwarp",
  sample: "/samples/unwarp.jpg",
  hint: "把弯曲、褶皱、透视变形的文档照片展平（UVDoc），左边原图、右边展平结果。",
  fields() {
    return [["format", "json"]];
  },
  summary(data) {
    return `${data.image.width}×${data.image.height}`;
  },
  render(view) {
    const { ctx, canvas, image, processed, settings } = view;
    if (settings.showOriginal || !processed) {
      view.drawImage(image);
    } else {
      const w = image.naturalWidth;
      const h = image.naturalHeight;
      const gap = Math.round(w * 0.02);
      canvas.width = w * 2 + gap;
      canvas.height = h;
      ctx.fillStyle = "#fff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(image, 0, 0);
      ctx.drawImage(processed, w + gap, 0);
    }
    view.result.replaceChildren(
      OcrUi.el("p", { text: "展平后的图片与原图同尺寸，可以再拿去做 OCR（通用 OCR 里勾选“先展平”会自动完成这一步）。" }),
      OcrUi.el("a", { href: processed?.src, download: "unwarped.jpg", text: "下载展平后的图片" }));
  },
});
