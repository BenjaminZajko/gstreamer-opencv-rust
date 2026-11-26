// Test EČV, krok 2: rozpoznávanie textu na výrezoch áut cez Apple Vision (vstavané v macOS).
//   swiftc -O tools/ocr/vision_ocr.swift -o target/vision_ocr
//   target/vision_ocr <priečinok s .jpg>  > ocr.csv
// Výstup CSV: subor,text,istota,x,y,w,h (rámček textu v pixeloch pôvodného výrezu, y od hora)
// Prechádza aj podpriečinky (jeden prejazd = jeden priečinok); SCALE=zväčšenie pred OCR.
import Foundation
import Vision
import AppKit
import CoreImage

let dir = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "."
let files = (FileManager.default.enumerator(atPath: dir)?.allObjects as? [String] ?? []).filter { $0.hasSuffix(".jpg") }.sorted()
print("subor,text,istota,x,y,w,h")
for f in files {
    let url = URL(fileURLWithPath: dir).appendingPathComponent(f)
    guard let img = NSImage(contentsOf: url), let cg0 = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { continue }
    // malé písmená: zväčšenie (SCALE, predvolene 2x, Lanczos) pomáha rozpoznávaniu
    let scale = Double(ProcessInfo.processInfo.environment["SCALE"] ?? "2") ?? 2
    var cg = cg0
    if scale != 1, let f = CIFilter(name: "CILanczosScaleTransform") {
        f.setValue(CIImage(cgImage: cg0), forKey: kCIInputImageKey)
        f.setValue(scale, forKey: kCIInputScaleKey)
        if let o = f.outputImage, let c = CIContext().createCGImage(o, from: o.extent) { cg = c }
    }
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = false
    req.minimumTextHeight = 0.0
    let h = VNImageRequestHandler(cgImage: cg, options: [:])
    try? h.perform([req])
    let W = Double(cg0.width), H = Double(cg0.height)
    for o in req.results ?? [] {
        guard let c = o.topCandidates(1).first else { continue }
        let b = o.boundingBox
        let t = c.string.replacingOccurrences(of: ",", with: " ").replacingOccurrences(of: "\"", with: "")
        print(String(format: "%@,%@,%.2f,%.0f,%.0f,%.0f,%.0f", f, t, c.confidence,
                     b.minX * W, (1 - b.maxY) * H, b.width * W, b.height * H))
    }
}
