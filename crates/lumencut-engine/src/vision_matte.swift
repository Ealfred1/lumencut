import Foundation
import AVFoundation
import Vision
import CoreImage
import CoreVideo
import CoreGraphics

// LumenCut v1.4.0 Native Apple Neural Engine Foreground & Hand-Gated Matte CLI
// Modes:
//   lumencut-vision-matte image <in.png> <out_mask.png> [person_accurate|foreground_instance|hand_gated]
//   lumencut-vision-matte video <in.mp4> <out_mask.mp4> [person_accurate|foreground_instance|hand_gated]

guard CommandLine.arguments.count >= 4 else {
    fputs("Usage: lumencut-vision-matte <image|video> <input> <output> [person_accurate|foreground_instance|hand_gated]\n", stderr)
    exit(1)
}

let mode = CommandLine.arguments[1]
let inPath = CommandLine.arguments[2]
let outPath = CommandLine.arguments[3]
let matteMode = CommandLine.arguments.count >= 5 ? CommandLine.arguments[4] : "person_accurate"
let ciCtx = CIContext(options: [.useSoftwareRenderer: false])

/// Render a soft dilated convex hull around detected 21-point hands + wrist-forearm projection
/// so `hand_gated` strictly isolates hands/forearms over tabletop HUDs without torso leaks.
func buildHandGateMask(on srcCI: CIImage, width: Int, height: Int, dilatePx: CGFloat = 34.0) -> CIImage? {
    let handReq = VNDetectHumanHandPoseRequest()
    handReq.maximumHandCount = 2
    let handler = VNImageRequestHandler(ciImage: srcCI, options: [:])
    try? handler.perform([handReq])
    guard let hands = handReq.results, !hands.isEmpty else { return nil }

    let colorSpace = CGColorSpaceCreateDeviceGray()
    guard let cgCtx = CGContext(
        data: nil, width: width, height: height,
        bitsPerComponent: 8, bytesPerRow: width,
        space: colorSpace, bitmapInfo: CGImageAlphaInfo.none.rawValue
    ) else { return nil }

    cgCtx.setFillColor(gray: 0.0, alpha: 1.0)
    cgCtx.fill(CGRect(x: 0, y: 0, width: width, height: height))
    cgCtx.setFillColor(gray: 1.0, alpha: 1.0)
    cgCtx.setStrokeColor(gray: 1.0, alpha: 1.0)
    cgCtx.setLineCap(.round)
    cgCtx.setLineJoin(.round)

    var drewAny = false
    for obs in hands {
        guard let allPts = try? obs.recognizedPoints(.all) else { continue }
        var pts: [CGPoint] = []
        for (_, p) in allPts where p.confidence > 0.15 {
            pts.append(CGPoint(x: p.location.x * CGFloat(width), y: p.location.y * CGFloat(height)))
        }
        guard pts.count >= 3 else { continue }
        drewAny = true

        // Draw thick filled circles at every joint + thick palm/finger strokes + forearm extension from middleMCP -> wrist
        for pt in pts {
            cgCtx.fillEllipse(in: CGRect(x: pt.x - dilatePx, y: pt.y - dilatePx, width: dilatePx * 2, height: dilatePx * 2))
        }
        if let wrist = allPts[.wrist], wrist.confidence > 0.15,
           let mid = allPts[.middleMCP], mid.confidence > 0.15 {
            let wx = wrist.location.x * CGFloat(width)
            let wy = wrist.location.y * CGFloat(height)
            let mx = mid.location.x * CGFloat(width)
            let my = mid.location.y * CGFloat(height)
            let dx = wx - mx
            let dy = wy - my
            let len = max(1.0, hypot(dx, dy))
            // Extend 3.5x hand-length down the forearm toward the frame edge
            let fx = wx + (dx / len) * max(CGFloat(width) * 0.35, len * 3.5)
            let fy = wy + (dy / len) * max(CGFloat(height) * 0.35, len * 3.5)
            cgCtx.setLineWidth(dilatePx * 3.2)
            cgCtx.move(to: CGPoint(x: mx, y: my))
            cgCtx.addLine(to: CGPoint(x: fx, y: fy))
            cgCtx.strokePath()
        }
    }
    guard drewAny, let cgImg = cgCtx.makeImage() else { return nil }
    let rawGate = CIImage(cgImage: cgImg)
    return rawGate
        .clampedToExtent()
        .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 12.0])
        .cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
}

func extractMatteCI(on srcCI: CIImage, targetW: Int, targetH: Int, modeName: String, seqHandler: VNSequenceRequestHandler?) -> (CIImage, Double) {
    let rect = CGRect(x: 0, y: 0, width: targetW, height: targetH)
    var maskOpt: CIImage? = nil

    if modeName == "foreground_instance", #available(macOS 14.0, *) {
        let req = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(ciImage: srcCI, options: [:])
        if (try? handler.perform([req])) != nil,
           let obs = req.results?.first {
            let instances = obs.allInstances
            if !instances.isEmpty,
               let pb = try? obs.generateScaledMaskForImage(forInstances: instances, from: handler) {
                let m = CIImage(cvPixelBuffer: pb)
                let sx = CGFloat(targetW) / max(1.0, m.extent.width)
                let sy = CGFloat(targetH) / max(1.0, m.extent.height)
                maskOpt = m.transformed(by: CGAffineTransform(scaleX: sx, y: sy)).cropped(to: rect)
            }
        }
    }

    // Person segmentation (primary for person_accurate AND hand_gated so desk tabletop never leaks!)
    if maskOpt == nil {
        let req = VNGeneratePersonSegmentationRequest()
        req.qualityLevel = .accurate
        req.outputPixelFormat = kCVPixelFormatType_OneComponent8
        if let sh = seqHandler {
            try? sh.perform([req], on: srcCI)
        } else {
            let h = VNImageRequestHandler(ciImage: srcCI, options: [:])
            try? h.perform([req])
        }
        if let obs = req.results?.first as? VNPixelBufferObservation {
            let m = CIImage(cvPixelBuffer: obs.pixelBuffer)
            let sx = CGFloat(targetW) / max(1.0, m.extent.width)
            let sy = CGFloat(targetH) / max(1.0, m.extent.height)
            maskOpt = m.transformed(by: CGAffineTransform(scaleX: sx, y: sy)).cropped(to: rect)
        }
    }

    var finalMask = maskOpt ?? CIImage(color: .black).cropped(to: rect)

    if modeName == "hand_gated", let gate = buildHandGateMask(on: srcCI, width: targetW, height: targetH, dilatePx: 26.0) {
        finalMask = finalMask.applyingFilter("CIMultiplyCompositing", parameters: [kCIInputBackgroundImageKey: gate]).cropped(to: rect)
    }

    // Measure mean mask coverage via CIAreaAverage for telemetry/QC
    let avgFilter = CIFilter(name: "CIAreaAverage", parameters: [
        kCIInputImageKey: finalMask,
        kCIInputExtentKey: CIVector(cgRect: rect)
    ])
    var coverage = 0.0
    if let avgImg = avgFilter?.outputImage {
        var px = [UInt8](repeating: 0, count: 4)
        ciCtx.render(avgImg, toBitmap: &px, rowBytes: 4, bounds: CGRect(x: 0, y: 0, width: 1, height: 1), format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB())
        coverage = Double(px[0]) / 255.0
    }
    return (finalMask, coverage)
}

func runImageMode() throws {
    guard let ciInput = CIImage(contentsOf: URL(fileURLWithPath: inPath)) else {
        throw NSError(domain: "LumenCutVision", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot load image \(inPath)"])
    }
    let w = max(16, Int(ciInput.extent.width.rounded()))
    let h = max(16, Int(ciInput.extent.height.rounded()))
    let (maskCI, cov) = extractMatteCI(on: ciInput, targetW: w, targetH: h, modeName: matteMode, seqHandler: nil)
    try ciCtx.writePNGRepresentation(of: maskCI, to: URL(fileURLWithPath: outPath), format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB())
    print("MASK_IMAGE_OK \(outPath) mode=\(matteMode) coverage=\(String(format: "%.4f", cov))")
}

func runVideoMode() throws {
    let inURL = URL(fileURLWithPath: inPath)
    let outURL = URL(fileURLWithPath: outPath)
    try? FileManager.default.removeItem(at: outURL)

    let asset = AVURLAsset(url: inURL)
    let sem = DispatchSemaphore(value: 0)
    var videoTrackOpt: AVAssetTrack? = nil
    var loadErr: Error? = nil

    Task {
        do {
            let tracks = try await asset.loadTracks(withMediaType: .video)
            videoTrackOpt = tracks.first
        } catch {
            loadErr = error
        }
        sem.signal()
    }
    sem.wait()
    if let e = loadErr { throw e }
    guard let vTrack = videoTrackOpt else {
        throw NSError(domain: "LumenCutVision", code: 3, userInfo: [NSLocalizedDescriptionKey: "No video track in \(inPath)"])
    }

    var naturalSize = CGSize(width: 720, height: 1280)
    var preferredTransform = CGAffineTransform.identity
    let sem2 = DispatchSemaphore(value: 0)
    Task {
        naturalSize = (try? await vTrack.load(.naturalSize)) ?? naturalSize
        preferredTransform = (try? await vTrack.load(.preferredTransform)) ?? preferredTransform
        sem2.signal()
    }
    sem2.wait()

    let transformedRect = CGRect(origin: .zero, size: naturalSize).applying(preferredTransform)
    let outW = max(16, Int(abs(transformedRect.width).rounded()))
    let outH = max(16, Int(abs(transformedRect.height).rounded()))
    let encW = (outW / 2) * 2
    let encH = (outH / 2) * 2

    let reader = try AVAssetReader(asset: asset)
    let readSettings: [String: Any] = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
    ]
    let readerOut = AVAssetReaderTrackOutput(track: vTrack, outputSettings: readSettings)
    readerOut.alwaysCopiesSampleData = false
    reader.add(readerOut)

    let writer = try AVAssetWriter(outputURL: outURL, fileType: .mp4)
    let writeSettings: [String: Any] = [
        AVVideoCodecKey: AVVideoCodecType.h264,
        AVVideoWidthKey: encW,
        AVVideoHeightKey: encH,
        AVVideoCompressionPropertiesKey: [
            AVVideoAverageBitRateKey: 4_000_000,
            AVVideoMaxKeyFrameIntervalKey: 1,
            AVVideoAllowFrameReorderingKey: false
        ]
    ]
    let writerIn = AVAssetWriterInput(mediaType: .video, outputSettings: writeSettings)
    writerIn.expectsMediaDataInRealTime = false
    let adaptorAttrs: [String: Any] = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        kCVPixelBufferWidthKey as String: encW,
        kCVPixelBufferHeightKey as String: encH
    ]
    let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: writerIn, sourcePixelBufferAttributes: adaptorAttrs)
    writer.add(writerIn)

    guard reader.startReading() else {
        throw reader.error ?? NSError(domain: "LumenCutVision", code: 4, userInfo: [NSLocalizedDescriptionKey: "Reader failed"])
    }
    guard writer.startWriting() else {
        throw writer.error ?? NSError(domain: "LumenCutVision", code: 5, userInfo: [NSLocalizedDescriptionKey: "Writer failed"])
    }
    writer.startSession(atSourceTime: .zero)

    let seqHandler = VNSequenceRequestHandler()
    var frameCount = 0
    var totalCov = 0.0
    var nonEmptyFrames = 0

    while let sample = readerOut.copyNextSampleBuffer() {
        let pts = CMSampleBufferGetPresentationTimeStamp(sample)
        guard let srcBuf = CMSampleBufferGetImageBuffer(sample) else { continue }

        var srcCI = CIImage(cvPixelBuffer: srcBuf)
        if !preferredTransform.isIdentity {
            srcCI = srcCI.transformed(by: preferredTransform)
            srcCI = srcCI.transformed(by: CGAffineTransform(translationX: -srcCI.extent.origin.x, y: -srcCI.extent.origin.y))
        }

        let (outCI, cov) = extractMatteCI(on: srcCI, targetW: encW, targetH: encH, modeName: matteMode, seqHandler: seqHandler)
        totalCov += cov
        if cov > 0.005 { nonEmptyFrames += 1 }

        while !writerIn.isReadyForMoreMediaData {
            usleep(1000)
        }
        guard let pool = adaptor.pixelBufferPool else { continue }
        var dstOpt: CVPixelBuffer? = nil
        CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &dstOpt)
        guard let dstBuf = dstOpt else { continue }

        ciCtx.render(outCI, to: dstBuf, bounds: CGRect(x: 0, y: 0, width: encW, height: encH), colorSpace: CGColorSpaceCreateDeviceRGB())
        adaptor.append(dstBuf, withPresentationTime: pts)
        frameCount += 1
    }

    writerIn.markAsFinished()
    let finSem = DispatchSemaphore(value: 0)
    writer.finishWriting {
        finSem.signal()
    }
    finSem.wait()
    if writer.status != .completed {
        throw writer.error ?? NSError(domain: "LumenCutVision", code: 6, userInfo: [NSLocalizedDescriptionKey: "Writer finish failed"])
    }
    let meanCov = frameCount > 0 ? totalCov / Double(frameCount) : 0.0
    print("MASK_VIDEO_OK \(outPath) mode=\(matteMode) frames=\(frameCount) non_empty=\(nonEmptyFrames) mean_coverage=\(String(format: "%.4f", meanCov)) size=\(encW)x\(encH)")
}

do {
    if mode == "image" {
        try runImageMode()
    } else if mode == "video" {
        try runVideoMode()
    } else {
        fputs("Unknown mode: \(mode)\n", stderr)
        exit(1)
    }
} catch {
    fputs("VisionMatteError: \(error)\n", stderr)
    exit(1)
}
