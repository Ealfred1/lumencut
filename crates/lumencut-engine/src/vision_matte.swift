import Foundation
import AVFoundation
import Vision
import CoreImage
import CoreVideo

// LumenCut Native Apple Neural Engine Person Segmentation CLI
// Modes:
//   lumencut-vision-matte image <in.png> <out_mask.png>
//   lumencut-vision-matte video <in.mp4> <out_mask.mp4>

guard CommandLine.arguments.count >= 4 else {
    fputs("Usage: lumencut-vision-matte <image|video> <input> <output>\n", stderr)
    exit(1)
}

let mode = CommandLine.arguments[1]
let inPath = CommandLine.arguments[2]
let outPath = CommandLine.arguments[3]
let ciCtx = CIContext(options: [.useSoftwareRenderer: false])

func runImageMode() throws {
    guard let ciInput = CIImage(contentsOf: URL(fileURLWithPath: inPath)) else {
        throw NSError(domain: "LumenCutVision", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot load image \(inPath)"])
    }
    let req = VNGeneratePersonSegmentationRequest()
    req.qualityLevel = .accurate
    req.outputPixelFormat = kCVPixelFormatType_OneComponent8
    let handler = VNImageRequestHandler(ciImage: ciInput, options: [:])
    try handler.perform([req])
    guard let obs = req.results?.first as? VNPixelBufferObservation else {
        throw NSError(domain: "LumenCutVision", code: 2, userInfo: [NSLocalizedDescriptionKey: "No person mask"])
    }
    let maskCI = CIImage(cvPixelBuffer: obs.pixelBuffer)
    let sx = ciInput.extent.width / maskCI.extent.width
    let sy = ciInput.extent.height / maskCI.extent.height
    let scaled = maskCI.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
    try ciCtx.writePNGRepresentation(of: scaled, to: URL(fileURLWithPath: outPath), format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB())
    print("MASK_IMAGE_OK \(outPath)")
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
    // Ensure even dimensions for H.264 encoder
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

    let req = VNGeneratePersonSegmentationRequest()
    req.qualityLevel = .accurate
    req.outputPixelFormat = kCVPixelFormatType_OneComponent8
    let seqHandler = VNSequenceRequestHandler()

    var frameCount = 0
    while let sample = readerOut.copyNextSampleBuffer() {
        let pts = CMSampleBufferGetPresentationTimeStamp(sample)
        guard let srcBuf = CMSampleBufferGetImageBuffer(sample) else { continue }

        var srcCI = CIImage(cvPixelBuffer: srcBuf)
        if !preferredTransform.isIdentity {
            srcCI = srcCI.transformed(by: preferredTransform)
            srcCI = srcCI.transformed(by: CGAffineTransform(translationX: -srcCI.extent.origin.x, y: -srcCI.extent.origin.y))
        }

        // Run Apple Neural Engine accurate person segmentation
        try seqHandler.perform([req], on: srcCI)
        var outCI: CIImage
        if let obs = req.results?.first as? VNPixelBufferObservation {
            let maskCI = CIImage(cvPixelBuffer: obs.pixelBuffer)
            let sx = CGFloat(encW) / maskCI.extent.width
            let sy = CGFloat(encH) / maskCI.extent.height
            outCI = maskCI.transformed(by: CGAffineTransform(scaleX: sx, y: sy))
        } else {
            outCI = CIImage(color: .black).cropped(to: CGRect(x: 0, y: 0, width: encW, height: encH))
        }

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
    print("MASK_VIDEO_OK \(outPath) frames=\(frameCount) size=\(encW)x\(encH)")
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
