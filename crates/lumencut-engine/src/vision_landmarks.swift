import Foundation
import AVFoundation
import Vision
import CoreImage
import CoreVideo

// LumenCut v1.4.0 Native Apple Neural Engine Hand & Face Landmark Tracker
// Single lockstep AVAssetReader pass:
//   - VNDetectHumanHandPoseRequest (up to 2 hands x 21 joints: indexTip, thumbTip, wrist, palmCenter)
//   - VNDetectFaceLandmarksRequest (leftPupil, rightPupil, eye bboxes, yaw/pitch/roll)
//   - Built-in Casiez One-Euro filter (min_cutoff=1.0, beta=smoothing_beta)
//   - Auto-detected tap events (sharp indexTip deceleration/reversal peaks) & horizontal swipe vectors
//
// Usage:
//   lumencut-vision-landmarks <in.mp4> <out.landmarks.json> [detect_hands=1] [detect_face=1] [beta=0.05]

guard CommandLine.arguments.count >= 3 else {
    fputs("Usage: lumencut-vision-landmarks <in.mp4> <out.landmarks.json> [detect_hands] [detect_face] [beta]\n", stderr)
    exit(1)
}

let inPath = CommandLine.arguments[1]
let outPath = CommandLine.arguments[2]
let detectHands = CommandLine.arguments.count >= 4 ? (CommandLine.arguments[3] != "0") : true
let detectFace = CommandLine.arguments.count >= 5 ? (CommandLine.arguments[4] != "0") : true
let smoothBeta: Double = CommandLine.arguments.count >= 6 ? (Double(CommandLine.arguments[5]) ?? 0.05) : 0.05

final class OneEuro1D {
    let minCutoff: Double
    let beta: Double
    let dCutoff: Double = 1.0
    var xPrev: Double? = nil
    var dxPrev: Double = 0.0

    init(minCutoff: Double = 1.0, beta: Double = 0.05) {
        self.minCutoff = max(0.01, minCutoff)
        self.beta = max(0.0, beta)
    }

    private func alpha(_ cutoff: Double, _ dt: Double) -> Double {
        let tau = 1.0 / (2.0 * Double.pi * max(1e-4, cutoff))
        return 1.0 / (1.0 + tau / max(1e-5, dt))
    }

    func filter(_ x: Double, dt: Double) -> Double {
        guard let prev = xPrev else {
            xPrev = x
            dxPrev = 0.0
            return x
        }
        let safeDt = max(1e-4, dt)
        let dx = (x - prev) / safeDt
        let aD = alpha(dCutoff, safeDt)
        let edx = aD * dx + (1.0 - aD) * dxPrev
        let cutoff = minCutoff + beta * abs(edx)
        let a = alpha(cutoff, safeDt)
        let out = a * x + (1.0 - a) * prev
        xPrev = out
        dxPrev = edx
        return out
    }
}

final class OneEuro2D {
    let fx: OneEuro1D
    let fy: OneEuro1D
    init(minCutoff: Double = 1.0, beta: Double = 0.05) {
        self.fx = OneEuro1D(minCutoff: minCutoff, beta: beta)
        self.fy = OneEuro1D(minCutoff: minCutoff, beta: beta)
    }
    func filter(_ x: Double, _ y: Double, dt: Double) -> [Double] {
        return [fx.filter(x, dt: dt), fy.filter(y, dt: dt)]
    }
}

func run() throws {
    let inURL = URL(fileURLWithPath: inPath)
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
        throw NSError(domain: "LumenCutLandmarks", code: 1, userInfo: [NSLocalizedDescriptionKey: "No video track in \(inPath)"])
    }

    var naturalSize = CGSize(width: 1280, height: 720)
    var preferredTransform = CGAffineTransform.identity
    var nominalFps: Float = 30.0
    let sem2 = DispatchSemaphore(value: 0)
    Task {
        naturalSize = (try? await vTrack.load(.naturalSize)) ?? naturalSize
        preferredTransform = (try? await vTrack.load(.preferredTransform)) ?? preferredTransform
        nominalFps = (try? await vTrack.load(.nominalFrameRate)) ?? 30.0
        sem2.signal()
    }
    sem2.wait()
    if nominalFps <= 1.0 { nominalFps = 30.0 }

    let transformedRect = CGRect(origin: .zero, size: naturalSize).applying(preferredTransform)
    let width = max(16, Int(abs(transformedRect.width).rounded()))
    let height = max(16, Int(abs(transformedRect.height).rounded()))

    let reader = try AVAssetReader(asset: asset)
    let readSettings: [String: Any] = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
    ]
    let readerOut = AVAssetReaderTrackOutput(track: vTrack, outputSettings: readSettings)
    readerOut.alwaysCopiesSampleData = false
    reader.add(readerOut)
    guard reader.startReading() else {
        throw reader.error ?? NSError(domain: "LumenCutLandmarks", code: 2, userInfo: [NSLocalizedDescriptionKey: "AVAssetReader failed"])
    }

    let handReq = VNDetectHumanHandPoseRequest()
    handReq.maximumHandCount = 2
    let faceReq = VNDetectFaceLandmarksRequest()
    let seqHandler = VNSequenceRequestHandler()
    let dt = 1.0 / Double(nominalFps)

    let primaryIndexFilter = OneEuro2D(minCutoff: 1.0, beta: smoothBeta)
    let primaryThumbFilter = OneEuro2D(minCutoff: 1.0, beta: smoothBeta)
    let primaryWristFilter = OneEuro2D(minCutoff: 1.0, beta: smoothBeta)
    let leftPupilFilter = OneEuro2D(minCutoff: 1.0, beta: smoothBeta)
    let rightPupilFilter = OneEuro2D(minCutoff: 1.0, beta: smoothBeta)

    var framesOut: [[String: Any]] = []
    var indexTrail: [(t: Double, x: Double, y: Double, conf: Double)] = []
    var activeHandFrames = 0
    var confidentHandFrames = 0
    var frameIdx = 0

    let keyJointNames: [(VNHumanHandPoseObservation.JointName, String)] = [
        (.wrist, "wrist"),
        (.thumbTip, "thumbTip"),
        (.thumbIP, "thumbIP"),
        (.indexTip, "indexTip"),
        (.indexDIP, "indexDIP"),
        (.indexPIP, "indexPIP"),
        (.indexMCP, "indexMCP"),
        (.middleTip, "middleTip"),
        (.middleMCP, "middleMCP"),
        (.ringTip, "ringTip"),
        (.littleTip, "littleTip"),
        (.littleMCP, "littleMCP"),
    ]

    while let sample = readerOut.copyNextSampleBuffer() {
        let pts = CMSampleBufferGetPresentationTimeStamp(sample)
        let tSec = CMTimeGetSeconds(pts)
        guard let srcBuf = CMSampleBufferGetImageBuffer(sample) else { continue }

        var srcCI = CIImage(cvPixelBuffer: srcBuf)
        if !preferredTransform.isIdentity {
            srcCI = srcCI.transformed(by: preferredTransform)
            srcCI = srcCI.transformed(by: CGAffineTransform(translationX: -srcCI.extent.origin.x, y: -srcCI.extent.origin.y))
        }

        var reqs: [VNRequest] = []
        if detectHands { reqs.append(handReq) }
        if detectFace { reqs.append(faceReq) }
        if !reqs.isEmpty {
            try? seqHandler.perform(reqs, on: srcCI)
        }

        var handsArr: [[String: Any]] = []
        if detectHands, let obsList = handReq.results {
            // Sort by chirality/confidence so primary hand stays stable
            let sorted = obsList.sorted { $0.confidence > $1.confidence }
            for (hIdx, obs) in sorted.enumerated() {
                var jointsDict: [String: [Double]] = [:]
                var minX = 1.0, maxX = 0.0, minY = 1.0, maxY = 0.0
                var sumX = 0.0, sumY = 0.0, cnt = 0.0
                var maxConf: Double = 0.0

                for (jName, label) in keyJointNames {
                    if let pt = try? obs.recognizedPoint(jName), pt.confidence > 0.15 {
                        // Convert Vision bottom-left origin -> standard top-left screen UV [0..1]
                        var nx = Double(pt.location.x)
                        var ny = 1.0 - Double(pt.location.y)
                        let c = Double(pt.confidence)
                        if hIdx == 0 {
                            if label == "indexTip" {
                                let sm = primaryIndexFilter.filter(nx, ny, dt: dt)
                                nx = sm[0]; ny = sm[1]
                            } else if label == "thumbTip" {
                                let sm = primaryThumbFilter.filter(nx, ny, dt: dt)
                                nx = sm[0]; ny = sm[1]
                            } else if label == "wrist" {
                                let sm = primaryWristFilter.filter(nx, ny, dt: dt)
                                nx = sm[0]; ny = sm[1]
                            }
                        }
                        jointsDict[label] = [nx, ny, c]
                        minX = min(minX, nx); maxX = max(maxX, nx)
                        minY = min(minY, ny); maxY = max(maxY, ny)
                        sumX += nx; sumY += ny; cnt += 1.0
                        maxConf = max(maxConf, c)
                    }
                }
                if cnt > 0 {
                    let palm = [sumX / cnt, sumY / cnt]
                    let chirality = obs.chirality == .left ? "left" : (obs.chirality == .right ? "right" : "unknown")
                    handsArr.append([
                        "chirality": chirality,
                        "confidence": maxConf,
                        "palm_center": palm,
                        "bbox": [minX, minY, maxX, maxY],
                        "joints": jointsDict
                    ])
                    if hIdx == 0 {
                        activeHandFrames += 1
                        if maxConf >= 0.70 { confidentHandFrames += 1 }
                        if let idxPt = jointsDict["indexTip"] {
                            indexTrail.append((t: tSec, x: idxPt[0], y: idxPt[1], conf: idxPt[2]))
                        }
                    }
                }
            }
        }

        var facesArr: [[String: Any]] = []
        if detectFace, let faceList = faceReq.results {
            for (fIdx, fobs) in faceList.enumerated() {
                let bb = fobs.boundingBox
                // Convert face bbox to top-left UV
                let fx = Double(bb.origin.x)
                let fy = 1.0 - Double(bb.origin.y + bb.size.height)
                let fw = Double(bb.size.width)
                let fh = Double(bb.size.height)

                func regionCenter(_ reg: VNFaceLandmarkRegion2D?) -> [Double]? {
                    guard let r = reg, r.pointCount > 0 else { return nil }
                    var sx = 0.0, sy = 0.0
                    for p in r.normalizedPoints {
                        sx += Double(bb.origin.x) + Double(p.x) * Double(bb.size.width)
                        sy += 1.0 - (Double(bb.origin.y) + Double(p.y) * Double(bb.size.height))
                    }
                    return [sx / Double(r.pointCount), sy / Double(r.pointCount)]
                }

                var lp = regionCenter(fobs.landmarks?.leftPupil) ?? regionCenter(fobs.landmarks?.leftEye)
                var rp = regionCenter(fobs.landmarks?.rightPupil) ?? regionCenter(fobs.landmarks?.rightEye)
                if fIdx == 0 {
                    if let l = lp { lp = leftPupilFilter.filter(l[0], l[1], dt: dt) }
                    if let r = rp { rp = rightPupilFilter.filter(r[0], r[1], dt: dt) }
                }

                var faceDict: [String: Any] = [
                    "confidence": Double(fobs.confidence),
                    "bbox": [fx, fy, fx + fw, fy + fh],
                    "yaw": fobs.yaw?.doubleValue ?? 0.0,
                    "pitch": fobs.pitch?.doubleValue ?? 0.0,
                    "roll": fobs.roll?.doubleValue ?? 0.0,
                ]
                if let l = lp { faceDict["leftPupil"] = l }
                if let r = rp { faceDict["rightPupil"] = r }
                facesArr.append(faceDict)
            }
        }

        framesOut.append([
            "frame": frameIdx,
            "time_s": tSec,
            "hands": handsArr,
            "faces": facesArr,
        ])
        frameIdx += 1
    }

    // Auto-detect gesture events from smoothed primary indexTip trajectory:
    //  1) Tap events: sharp downward Y-velocity peak followed by deceleration/reversal
    //  2) Swipe events: sustained horizontal displacement >= 0.14 frame width in <= 0.65s
    var eventsOut: [[String: Any]] = []
    if indexTrail.count >= 5 {
        var lastTapT = -1.0
        for i in 2..<(indexTrail.count - 2) {
            let prev = indexTrail[i - 2]
            let curr = indexTrail[i]
            let next = indexTrail[i + 2]
            let dt1 = max(1e-3, curr.t - prev.t)
            let dt2 = max(1e-3, next.t - curr.t)
            let vyIn = (curr.y - prev.y) / dt1
            let vyOut = (next.y - curr.y) / dt2
            let vxAbs = abs(curr.x - prev.x) / dt1
            // Downward push (> 0.18 screen/s) followed by sharp stop/rebound, not a horizontal swipe
            if vyIn > 0.18 && (vyIn - vyOut) > 0.28 && vxAbs < 0.45 && (curr.t - lastTapT) > 0.35 {
                eventsOut.append([
                    "type": "tap",
                    "time_s": curr.t,
                    "xy": [curr.x, curr.y],
                    "strength": min(1.0, (vyIn - vyOut) / 0.8),
                ])
                lastTapT = curr.t
            }
        }

        var lastSwipeT = -1.0
        let win = max(4, Int(round(Double(nominalFps) * 0.35)))
        if indexTrail.count > win {
            for i in win..<indexTrail.count {
                let a = indexTrail[i - win]
                let b = indexTrail[i]
                let dx = b.x - a.x
                let dy = abs(b.y - a.y)
                let span = b.t - a.t
                if span > 0.08 && span <= 0.75 && abs(dx) >= 0.16 && dy < abs(dx) * 0.75 && (b.t - lastSwipeT) > 0.50 {
                    eventsOut.append([
                        "type": dx > 0 ? "swipe_right" : "swipe_left",
                        "time_s": a.t + span * 0.5,
                        "start_s": a.t,
                        "end_s": b.t,
                        "dx": dx,
                        "xy": [b.x, b.y],
                    ])
                    lastSwipeT = b.t
                }
            }
        }
    }

    let confRatio = activeHandFrames > 0 ? Double(confidentHandFrames) / Double(activeHandFrames) : 0.0
    let payload: [String: Any] = [
        "backend": "apple_vision_ane_v140",
        "width": width,
        "height": height,
        "fps": Double(nominalFps),
        "frame_count": frameIdx,
        "active_hand_frames": activeHandFrames,
        "confident_hand_frames": confidentHandFrames,
        "hand_confidence_ge_070_ratio": confRatio,
        "smoothing_beta": smoothBeta,
        "events": eventsOut,
        "frames": framesOut,
    ]

    let data = try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted])
    try data.write(to: URL(fileURLWithPath: outPath))
    print("LANDMARKS_OK \(outPath) frames=\(frameIdx) active_hands=\(activeHandFrames) conf_ratio=\(String(format: "%.3f", confRatio)) events=\(eventsOut.count)")
}

do {
    try run()
} catch {
    fputs("VisionLandmarksError: \(error)\n", stderr)
    exit(1)
}
