// Batch OCR with Apple Vision. usage: ocr <dir_of_jpgs> <out.jsonl> [fast]
// Each output line: {"f":"000123.jpg","t":[["TEXT",conf,x,y,w,h],...]}  (normalized coords, origin bottom-left)
import Foundation
import Vision
import AppKit
let args = CommandLine.arguments
let dir = URL(fileURLWithPath: args[1]); let out = args[2]; let fast = args.count > 3
let files = try! FileManager.default.contentsOfDirectory(atPath: dir.path).filter { $0.hasSuffix(".jpg") }.sorted()
var results = [String?](repeating: nil, count: files.count)
let lock = NSLock()
DispatchQueue.concurrentPerform(iterations: files.count) { i in
    autoreleasepool {
        let url = dir.appendingPathComponent(files[i])
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
              let img = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return }
        let req = VNRecognizeTextRequest()
        req.recognitionLevel = fast ? .fast : .accurate
        req.usesLanguageCorrection = false
        req.minimumTextHeight = 0.15
        try? VNImageRequestHandler(cgImage: img, options: [:]).perform([req])
        var items: [[Any]] = []
        for o in (req.results ?? []) {
            guard let c = o.topCandidates(1).first else { continue }
            let b = o.boundingBox
            items.append([c.string, Double(c.confidence), Double(b.origin.x), Double(b.origin.y), Double(b.width), Double(b.height)])
        }
        let d = try! JSONSerialization.data(withJSONObject: ["f": files[i], "t": items])
        lock.lock(); results[i] = String(data: d, encoding: .utf8); lock.unlock()
    }
}
let s = results.compactMap { $0 }.joined(separator: "\n") + "\n"
try! s.write(toFile: out, atomically: true, encoding: .utf8)
print("ocr: \(files.count) images -> \(out)")
