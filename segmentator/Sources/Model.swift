// What a scan in the queue is, and where the AI tools are installed (no UI here).
import Foundation

/// The install made once per computer by segmentation/install.py: segment.py and its Python. Segmentator never
/// downloads the model again; it runs what is already there.
struct Installation {
    let segmentation: URL
    let python: URL

    static let locationFile = FileManager.default.homeDirectoryForCurrentUser
        .appending(path: "Library/Application Support/OMFS Planner/installation.json")

    /// installation.json first (written by install.py), then the usual places on the development Mac.
    static func find() -> Installation? {
        let fm = FileManager.default
        let home = fm.homeDirectoryForCurrentUser
        var candidates: [(URL, URL)] = []
        if let data = try? Data(contentsOf: locationFile),
           let saved = try? JSONSerialization.jsonObject(with: data) as? [String: String],
           let folder = saved["segmentation"], let python = saved["python"] {
            candidates.append((URL(fileURLWithPath: folder), URL(fileURLWithPath: python)))
        }
        let repo = home.appending(path: "Projects/omfs-planner/segmentation")
        candidates.append((repo, repo.appending(path: ".venv/bin/python")))
        candidates.append((repo, home.appending(path: "miniconda3/envs/dentalseg/bin/python")))
        for (folder, python) in candidates
        where fm.isExecutableFile(atPath: python.path) && fm.fileExists(atPath: folder.appending(path: "segment.py").path) {
            return Installation(segmentation: folder, python: python)
        }
        return nil
    }

    func script(_ name: String) -> String { segmentation.appending(path: name).path }

    var hasLandmarks: Bool { FileManager.default.fileExists(atPath: segmentation.appending(path: "model/ALI").path) }
    var hasAnatomy: Bool { FileManager.default.fileExists(atPath: segmentation.appending(path: "model/AMASSS").path) }
}

enum CaseState: String, Codable {
    case inspecting, ready, waiting, running, done, failed, cancelled    // ready: read, waits for « Démarrer »
}

/// One script run for a scan, in this order.
enum Job: String, Codable {
    case segmentation, landmarks, anatomy

    var label: String {
        switch self {
        case .segmentation: "Segmentation IA (os, dents, canal)"
        case .landmarks: "Repères céphalométriques"
        case .anatomy: "Peau et voies aériennes"
        }
    }
}

enum StepStatus: String, Codable {
    case pending, running, done, failed
}

struct Step: Codable, Identifiable {
    var job: Job
    var status: StepStatus = .pending
    var seconds: Int?
    var message = ""
    var id: Job { job }
}

/// One DICOM series of the export, as listed by dicom_input.py --apercus.
struct SeriesInfo: Codable, Identifiable, Hashable {
    let id: String
    let label: String
    let count: Int
    let usable: Bool
    let recommended: Bool
    let preview: String?
}

struct ScanCase: Codable, Identifiable {
    var id = UUID()
    var input: String
    var name: String
    var isFolder: Bool?              // read once when added (views never touch the disk: macOS may ask permission)
    var state: CaseState = .inspecting
    var series: [SeriesInfo] = []
    var seriesID: String?
    var precise = true
    var landmarks = true
    var skin = true
    var airway = false
    var steps: [Step] = []
    var message = ""
    var output: String?              // the .seg.nrrd, once written
    var files: [ResultFile] = []     // what this scan wrote, listed once when it finished (never from a view)
    var started: Date?
    var finished: Date?
    // the running step: when it started, and segment.py's last PROGRES line
    var stepStarted: Date?
    var reportedFraction: Double?
    var reportedRemaining: Double?
    var reportedAt: Date?
    var stage = ""

    static let volumeExtensions = [".nii.gz", ".nrrd", ".nii", ".mha", ".mhd"]

    var isVolumeFile: Bool {
        let name = input.lowercased()
        return Self.volumeExtensions.contains { name.hasSuffix($0) }
    }

    /// Same naming as the scripts (dicom_input.read_input): a volume by its name, a DICOM export by its folder.
    static func name(for url: URL) -> String {
        var isDir: ObjCBool = false
        FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir)
        if isDir.boolValue { return url.lastPathComponent }
        let lower = url.lastPathComponent.lowercased()
        for ext in volumeExtensions where lower.hasSuffix(ext) {
            return String(url.lastPathComponent.dropLast(ext.count))
        }
        return url.deletingLastPathComponent().lastPathComponent
    }

    /// The folder the results are written to (next to the export, where Blender's Nouveau cas finds them).
    var resultFolder: URL {
        let url = URL(fileURLWithPath: input)
        if isFolder == true || isVolumeFile { return url.deletingLastPathComponent() }
        return url.deletingLastPathComponent().deletingLastPathComponent()
    }

    var anatomyCodes: [String] { (skin ? ["SKIN"] : []) + (airway ? ["UAW"] : []) }

    var plannedJobs: [Job] {
        [.segmentation] + (landmarks ? [.landmarks] : []) + (anatomyCodes.isEmpty ? [] : [.anatomy])
    }

    /// Seconds, measured on the M5 Pro (2026-12-11, CT 512 x 512 x 285: precise 26 min, landmarks 14 min 30,
    /// skin 2 min 40).
    func estimate(_ job: Job) -> Double {
        switch job {
        case .segmentation: precise ? 1600 : 170
        case .landmarks: 870
        case .anatomy: 160 * Double(anatomyCodes.count)
        }
    }

    var totalEstimate: Double { plannedJobs.map(estimate).reduce(0, +) }

    /// (overall fraction, seconds left) of a running scan at `now`.
    func progress(now: Date) -> (Double, Double) {
        guard state == .running, let current = steps.firstIndex(where: { $0.status == .running }) else {
            return (state == .done ? 1 : 0, 0)
        }
        let done = steps[..<current].map { estimate($0.job) }.reduce(0, +)
        let later = steps[(current + 1)...].map { estimate($0.job) }.reduce(0, +)
        let elapsed = now.timeIntervalSince(stepStarted ?? now)
        var length = max(estimate(steps[current].job), elapsed + 10)
        var fraction = elapsed / length
        if steps[current].job == .segmentation, let left = reportedRemaining, let at = reportedAt {
            let remaining = max(0, left - now.timeIntervalSince(at))
            length = elapsed + remaining
            fraction = max(reportedFraction ?? 0, length > 0 ? elapsed / length : 0)
        }
        let remaining = max(0, length - elapsed)
        let overall = (done + fraction * length) / max(done + length + later, 1)
        return (min(overall, 1), remaining + later)
    }
}

struct ResultFile: Codable, Hashable {
    let path: String
    let bytes: Int
}

/// The files a finished scan wrote next to the export: <base>_… with the scripts' suffixes. Reading a folder
/// such as Downloads can wait on macOS's permission prompt: call it off the main thread.
func resultFiles(of scan: ScanCase) -> [ResultFile] {
    let seg = scan.output.map { URL(fileURLWithPath: $0) }
    let folder = seg?.deletingLastPathComponent() ?? scan.resultFolder
    let base = seg?.lastPathComponent.replacingOccurrences(of: "_segmentation.seg.nrrd", with: "") ?? scan.name
    let suffixes = ["_segmentation.seg.nrrd", "_probabilites.nrrd", "_reperes_ia.json", "_anatomie_ia.json",
                    "_peau.stl", "_voies_aeriennes.stl"]
    return suffixes.compactMap { suffix in
        let path = folder.appending(path: base + suffix).path
        guard let size = (try? FileManager.default.attributesOfItem(atPath: path))?[.size] as? Int else { return nil }
        return ResultFile(path: path, bytes: size)
    }
}

/// "≈ 12 min", "≈ 1 h 05", "moins d'une minute".
func duration(_ seconds: Double) -> String {
    let minutes = Int((seconds / 60).rounded())
    if seconds < 60 { return "moins d'une minute" }
    if minutes < 60 { return "≈ \(minutes) min" }
    return String(format: "≈ %d h %02d", minutes / 60, minutes % 60)
}

/// "34 min 12 s" for a measured time.
func elapsed(_ seconds: Double) -> String {
    let s = Int(seconds)
    return s >= 60 ? "\(s / 60) min \(s % 60) s" : "\(s) s"
}
