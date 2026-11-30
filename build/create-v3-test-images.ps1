# Creates the 3.0 model test images under test/assets/v3/ (see test/assets/v3/README.md):
#  * PaddleX demo images (Apache-2.0) for layout, wired table, seal and document unwarping;
#    layout.jpg is re-encoded (JPEG q85) to keep it small.
#  * a borderless ("wireless") table rendered here;
#  * one single-line image per PP-OCRv5 language model (#44) in rec/<lang>.png (+ <lang>.txt), drawn
#    with GDI TextRenderer (Uniscribe shaping, so Arabic joining and Indic conjuncts come out right;
#    Pillow without libraqm does not shape them).
# Windows only; fonts are the stock Windows 11 ones. Re-running overwrites the images, after which
# build/create-v3-goldens.py must be re-run.
#
#   pwsh -NoProfile -File build/create-v3-test-images.ps1
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Windows.Forms

$root = (Resolve-Path "$PSScriptRoot\..").Path
$v3 = Join-Path $root "test\assets\v3"
$out = Join-Path $v3 "rec"
New-Item -ItemType Directory -Force $out | Out-Null

function Save-Jpeg([System.Drawing.Image]$img, [string]$path, [long]$quality) {
    $codec = [System.Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() | Where-Object MimeType -eq "image/jpeg"
    $ep = New-Object System.Drawing.Imaging.EncoderParameters(1)
    $ep.Param[0] = New-Object System.Drawing.Imaging.EncoderParameter([System.Drawing.Imaging.Encoder]::Quality, $quality)
    $img.Save($path, $codec, $ep)
}

# PaddleX demo images.
$demo = "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image"
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) "simdocr-v3-demo"
New-Item -ItemType Directory -Force $tmp | Out-Null
foreach ($pair in @(@("layout.jpg", "layout.jpg"), @("table_recognition.jpg", "table-wired.jpg"),
                    @("seal_text_det.png", "seal.png"), @("doc_test.jpg", "unwarp.jpg"))) {
    $src, $dst = $pair
    $file = Join-Path $tmp $src
    Invoke-WebRequest "$demo/$src" -OutFile $file
    if ($src -eq "layout.jpg") {
        $img = [System.Drawing.Image]::FromFile($file)
        Save-Jpeg $img (Join-Path $v3 $dst) 85
        $img.Dispose()
    } else {
        Copy-Item $file (Join-Path $v3 $dst) -Force
    }
    "{0,-24} -> {1}" -f $src, $dst
}

# Borderless table: a header rule only, no cell borders.
$rows = @(
    @("Item", "Qty", "Unit price", "Amount"),
    @("Notebook", "12", "3.50", "42.00"),
    @("Pencil", "40", "0.80", "32.00"),
    @("Stapler", "2", "15.90", "31.80"),
    @("Paper A4", "5", "26.00", "130.00"),
    @("Total", "", "", "235.80"))
$colX = @(20, 220, 320, 470)
$font = New-Object System.Drawing.Font("Arial", 20, [System.Drawing.FontStyle]::Regular, [System.Drawing.GraphicsUnit]::Pixel)
$bold = New-Object System.Drawing.Font("Arial", 20, [System.Drawing.FontStyle]::Bold, [System.Drawing.GraphicsUnit]::Pixel)
$bmp = New-Object System.Drawing.Bitmap(600, (20 + 44 * $rows.Count), ([System.Drawing.Imaging.PixelFormat]::Format24bppRgb))
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.Clear([System.Drawing.Color]::White)
$g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
for ($r = 0; $r -lt $rows.Count; $r++) {
    $f = if ($r -eq 0 -or $r -eq $rows.Count - 1) { $bold } else { $font }
    for ($c = 0; $c -lt 4; $c++) {
        $g.DrawString($rows[$r][$c], $f, [System.Drawing.Brushes]::Black, [single]$colX[$c], [single](18 + 44 * $r))
    }
}
$g.DrawLine([System.Drawing.Pens]::Black, 12, 54, 588, 54)
$g.Dispose()
$bmp.Save((Join-Path $v3 "table-wireless.png"), [System.Drawing.Imaging.ImageFormat]::Png)
$bmp.Dispose(); $font.Dispose(); $bold.Dispose()
"table-wireless.png rendered"


# lang (package suffix) -> font, text. The texts only use characters from each model's dictionary.
$lines = [ordered]@{
    "korean"     = @("Malgun Gothic", "안녕하세요 반갑습니다 2026")
    "eslav"      = @("Arial", "Привет, как дела? Добрый день")
    "cyrillic"   = @("Arial", "Добре дошли в София")
    "arabic"     = @("Arial", "مرحبا بكم في المدينة")
    "th"         = @("Leelawadee UI", "สวัสดีครับ ยินดีต้อนรับ")
    "el"         = @("Arial", "Καλημέρα κόσμε, τι κάνεις;")
    "devanagari" = @("Nirmala UI", "नमस्ते दुनिया, आप कैसे हैं")
    "ta"         = @("Nirmala UI", "வணக்கம் உலகம்")
    "te"         = @("Nirmala UI", "నమస్కారం ప్రపంచం")
    "latin"      = @("Arial", "Façade naïve, Größe und déjà vu")
    "en"         = @("Arial", "Hello World, the quick brown fox 2026")
}

$flags = [System.Windows.Forms.TextFormatFlags]::NoPadding -bor [System.Windows.Forms.TextFormatFlags]::SingleLine
foreach ($k in $lines.Keys) {
    $fontName, $text = $lines[$k]
    $font = New-Object System.Drawing.Font($fontName, 22, [System.Drawing.FontStyle]::Regular, [System.Drawing.GraphicsUnit]::Pixel)
    $size = [System.Windows.Forms.TextRenderer]::MeasureText($text, $font, [System.Drawing.Size]::Empty, $flags)
    $w = $size.Width + 16; $h = $size.Height + 12
    $bmp = New-Object System.Drawing.Bitmap($w, $h, [System.Drawing.Imaging.PixelFormat]::Format24bppRgb)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.Clear([System.Drawing.Color]::White)
    [System.Windows.Forms.TextRenderer]::DrawText($g, $text, $font, (New-Object System.Drawing.Point(8, 6)), [System.Drawing.Color]::Black, [System.Drawing.Color]::White, $flags)
    $g.Dispose()
    $path = Join-Path $out "$k.png"
    $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
    $bmp.Dispose(); $font.Dispose()
    [System.IO.File]::WriteAllText((Join-Path $out "$k.txt"), $text, (New-Object System.Text.UTF8Encoding($false)))
    "{0,-11} {1}x{2} {3}" -f $k, $w, $h, $path
}
