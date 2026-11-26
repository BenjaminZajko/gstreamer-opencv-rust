// Test EČV, krok 3: nájde na výreze auta obdĺžnik značky (Apple Vision), vyrovná ho, zväčší,
// uloží a prečíta.
//   swiftc -O tools/ocr/plate_find.swift -o target/plate_find
//   target/plate_find <priečinok s výrezmi áut> <výstupný priečinok>  > znacky.csv
// Výstup CSV: subor,znacka_jpg,sirka_px,vyska_px,text,istota
import Foundation
import Vision
import AppKit
import CoreImage

let args = CommandLine.arguments
let dir = args.count > 1 ? args[1] : "."
let outDir = args.count > 2 ? args[2] : "znacky"
try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
let files = (FileManager.default.enumerator(atPath: dir)?.allObjects as? [String] ?? []).filter { $0.hasSuffix(".jpg") }.sorted()
let ctx = CIContext()
print("subor,znacka_jpg,sirka_px,vyska_px,text,istota")

func ocr(_ cg: CGImage) -> (String, Float) {
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = false
    req.minimumTextHeight = 0.0
    try? VNImageRequestHandler(cgImage: cg, options: [:]).perform([req])
    var best = ("", Float(0))
    for o in req.results ?? [] {
        if let c = o.topCandidates(1).first, c.string.count > best.0.count { best = (c.string, c.confidence) }
    }
    return best
}

var n = 0
for f in files {
    let url = URL(fileURLWithPath: dir).appendingPathComponent(f)
    guard let img = NSImage(contentsOf: url), let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { continue }
    let W = CGFloat(cg.width), H = CGFloat(cg.height)
    // značka: plochý obdĺžnik (EÚ 520x110 mm, pomer ~4,7; pri šikmom pohľade menší)
    let req = VNDetectRectanglesRequest()
    req.minimumAspectRatio = 0.12
    req.maximumAspectRatio = 0.5
    req.minimumSize = 0.03
    req.maximumObservations = 6
    req.minimumConfidence = 0.3
    req.quadratureTolerance = 30
    try? VNImageRequestHandler(cgImage: cg, options: [:]).perform([req])
    let ci = CIImage(cgImage: cg)
    var k = 0
    for r in req.results ?? [] {
        // len spodná polovica auta (značka je na nárazníku)
        if r.boundingBox.midY > 0.6 { continue }
        let pw = r.boundingBox.width * W, ph = r.boundingBox.height * H
        if pw < 20 || pw > W * 0.6 { continue }
        func pt(_ p: CGPoint) -> CIVector { CIVector(x: p.x * W, y: p.y * H) }
        guard let pc = CIFilter(name: "CIPerspectiveCorrection") else { continue }
        pc.setValue(ci, forKey: kCIInputImageKey)
        pc.setValue(pt(r.topLeft), forKey: "inputTopLeft")
        pc.setValue(pt(r.topRight), forKey: "inputTopRight")
        pc.setValue(pt(r.bottomLeft), forKey: "inputBottomLeft")
        pc.setValue(pt(r.bottomRight), forKey: "inputBottomRight")
        guard var plate = pc.outputImage else { continue }
        // zväčšenie na šírku ~400 px
        let s = 400 / max(plate.extent.width, 1)
        if let lz = CIFilter(name: "CILanczosScaleTransform") {
            lz.setValue(plate, forKey: kCIInputImageKey)
            lz.setValue(s, forKey: kCIInputScaleKey)
            if let o = lz.outputImage { plate = o }
        }
        guard let pcg = ctx.createCGImage(plate, from: plate.extent) else { continue }
        let (t, c) = ocr(pcg)
        let name = f.replacingOccurrences(of: "/", with: "_").replacingOccurrences(of: ".jpg", with: "_z\(k).jpg")
        let rep = NSBitmapImageRep(cgImage: pcg)
        if let d = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.95]) {
            try? d.write(to: URL(fileURLWithPath: outDir).appendingPathComponent(name))
        }
        let tt = t.replacingOccurrences(of: ",", with: " ")
        print(String(format: "%@,%@,%.0f,%.0f,%@,%.2f", f, name, pw, ph, tt, c))
        k += 1
        n += 1
    }
}
FileHandle.standardError.write("nájdených obdĺžnikov: \(n)\n".data(using: .utf8)!)
