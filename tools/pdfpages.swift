// Render PDF pages to PNG: pdfpages <in.pdf> <out_prefix> [scale]
import Foundation; import PDFKit; import AppKit
let a = CommandLine.arguments; let doc = PDFDocument(url: URL(fileURLWithPath: a[1]))!; let sc = a.count > 3 ? Double(a[3])! : 1.4
for i in 0..<doc.pageCount {
    let p = doc.page(at: i)!; let r = p.bounds(for: .mediaBox); let w = Int(r.width * sc), h = Int(r.height * sc)
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: w, pixelsHigh: h, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState(); let ctx = NSGraphicsContext(bitmapImageRep: rep)!; NSGraphicsContext.current = ctx
    ctx.cgContext.setFillColor(NSColor.white.cgColor); ctx.cgContext.fill(CGRect(x: 0, y: 0, width: w, height: h))
    ctx.cgContext.scaleBy(x: sc, y: sc); p.draw(with: .mediaBox, to: ctx.cgContext); NSGraphicsContext.restoreGraphicsState()
    try! rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(a[2])\(i+1).png"))
}
print(doc.pageCount)
