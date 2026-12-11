// The queue: scans run one at a time (one GPU), kept on disk so it resumes after a restart.
import AppKit
import Foundation
import Observation

@Observable
final class ScanQueue {
    static let shared = ScanQueue()
    static let folder = FileManager.default.homeDirectoryForCurrentUser
        .appending(path: "Library/Application Support/OMFS Planner/Segmentator")
    static var saveFile: URL { folder.appending(path: "file.json") }

    var cases: [ScanCase] = []
    var selection: UUID?
    var paused = false
    var keepAwake = true { didSet { save(); updateActivity() } }
    var now = Date()
    var dropTargeted = false            // a file is dragged over the window
    let installation = Installation.find()

    @ObservationIgnored private var process: Process?
    @ObservationIgnored private var runningID: UUID?
    @ObservationIgnored private var cancelRequested = false
    @ObservationIgnored private var quitting = false
    @ObservationIgnored private var activity: NSObjectProtocol?
    @ObservationIgnored private var lastLog = ""
    @ObservationIgnored private var timer: Timer?

    private struct Saved: Codable {
        var cases: [ScanCase]
        var keepAwake: Bool
    }

    init() {
        load()
        for i in cases.indices where cases[i].state == .running {
            reset(i)                                 // interrupted (app quit, restart): from the start again
        }
        for c in cases where c.state == .inspecting { inspect(c.id) }
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            self?.now = Date()
            self?.pump()
        }
    }

    // MARK: - Adding, removing

    func add(_ urls: [URL]) {
        for url in urls {
            let path = url.standardizedFileURL.path
            if cases.contains(where: { $0.input == path && [.inspecting, .ready, .waiting, .running].contains($0.state) }) {
                continue
            }
            var isDir: ObjCBool = false
            FileManager.default.fileExists(atPath: path, isDirectory: &isDir)
            let scan = ScanCase(input: path, name: ScanCase.name(for: url), isFolder: isDir.boolValue)
            cases.append(scan)
            selection = scan.id
            inspect(scan.id)
        }
        save()
    }

    func remove(_ id: UUID) {
        guard let i = index(id), cases[i].state != .running else { return }
        try? FileManager.default.removeItem(at: previews(id))
        cases.remove(at: i)
        if selection == id { selection = nil }
        save()
    }

    func retry(_ id: UUID) {
        guard let i = index(id) else { return }
        if cases[i].series.isEmpty && !cases[i].isVolumeFile {
            cases[i].state = .inspecting
            inspect(id)
        } else {
            reset(i)
            cases[i].state = .ready                  // back to the series and options, then « Démarrer »
        }
        save()
    }

    func cancel(_ id: UUID) {
        guard let i = index(id) else { return }
        if id == runningID, let process {
            cancelRequested = true
            stop(process)
        } else if cases[i].state == .waiting {
            cases[i].state = .ready                  // out of the queue, options kept
            save()
        }
    }

    /// « Démarrer »: into the queue, with the series and options chosen.
    func start(_ id: UUID) {
        guard let i = index(id), cases[i].state == .ready else { return }
        cases[i].state = .waiting
        save()
        pump()
    }

    /// Every scan that is read and waiting for « Démarrer », with its recommended series.
    func startAllReady() {
        for i in cases.indices where cases[i].state == .ready { cases[i].state = .waiting }
        save()
        pump()
    }

    var readyCount: Int { cases.filter { $0.state == .ready }.count }

    /// The app quits: the running scan stops and goes back to the queue (it starts again at the next launch).
    func stopForQuit() {
        quitting = true
        if let process { stop(process) }
        if let id = runningID, let i = index(id) { reset(i) }
        save()
    }

    var isRunning: Bool { runningID != nil }

    /// Change the options of a scan not started yet; saved at once.
    func update(_ id: UUID, _ change: (inout ScanCase) -> Void) {
        guard let i = index(id), [.ready, .waiting].contains(cases[i].state) else { return }
        change(&cases[i])
        save()
    }

    func index(_ id: UUID) -> Int? { cases.firstIndex { $0.id == id } }

    /// When everything queued should be finished.
    var finishTime: Date? {
        var seconds = 0.0
        for c in cases {
            switch c.state {
            case .running: seconds += c.progress(now: now).1
            case .waiting, .inspecting: seconds += c.totalEstimate
            default: break
            }
        }
        return seconds > 0 ? now.addingTimeInterval(seconds) : nil
    }

    // MARK: - Series previews (dicom_input.py)

    private func previews(_ id: UUID) -> URL { Self.folder.appending(path: "apercus/\(id.uuidString)") }

    private func inspect(_ id: UUID) {
        guard let i = index(id) else { return }
        if cases[i].isVolumeFile {
            cases[i].state = .ready
            save()
            return
        }
        guard let installation else { return }
        var output = Data()
        let args = [installation.script("dicom_input.py"), cases[i].input, "--apercus", previews(id).path]
        _ = launch(args, onData: { output.append($0) }, onLine: nil) { [weak self] status, errors in
            guard let self, let i = self.index(id) else { return }
            struct Listing: Decodable { let series: [SeriesInfo] }
            if status == 0, let listing = try? JSONDecoder().decode(Listing.self, from: output) {
                self.cases[i].series = listing.series
                self.cases[i].seriesID = listing.series.first(where: \.recommended)?.id
                self.cases[i].state = .ready
            } else {
                self.cases[i].state = .failed
                self.cases[i].message = Self.lastLine(errors) ?? "Lecture de l'export impossible"
            }
            self.save()
        }
    }

    // MARK: - Running, one scan at a time

    private func reset(_ i: Int) {
        cases[i].state = .waiting
        cases[i].steps = []
        cases[i].message = ""
        cases[i].stage = ""
        cases[i].started = nil
        cases[i].finished = nil
        cases[i].reportedFraction = nil
        cases[i].reportedRemaining = nil
    }

    func pump() {
        updateActivity()
        guard !paused, !quitting, runningID == nil, installation != nil,
              let i = cases.firstIndex(where: { $0.state == .waiting }) else { return }
        cases[i].state = .running
        cases[i].started = Date()
        cases[i].steps = cases[i].plannedJobs.map { Step(job: $0) }
        runningID = cases[i].id
        save()
        runStep(cases[i].id, 0)
    }

    private func arguments(_ c: ScanCase, _ job: Job, _ installation: Installation) -> [String] {
        let series = c.seriesID.map { ["--serie", $0] } ?? []
        switch job {
        case .segmentation:
            return [installation.script("segment.py"), "--progres", "--sans-ouvrir"]
                + (c.precise ? [] : ["--rapide"]) + series + [c.input]
        case .landmarks:
            return [installation.script("landmarks_ai.py"), "--device", "mps"] + series + [c.input]
        case .anatomy:
            return [installation.script("anatomy_ai.py"), "--device", "mps",
                    "--structures", c.anatomyCodes.joined(separator: ",")] + series + [c.input]
        }
    }

    private func runStep(_ id: UUID, _ n: Int) {
        guard let installation, let i = index(id) else { return }
        guard n < cases[i].steps.count else { return finish(id) }
        cases[i].steps[n].status = .running
        cases[i].stepStarted = Date()
        cases[i].reportedFraction = nil
        cases[i].reportedRemaining = nil
        cases[i].stage = cases[i].steps[n].job.label
        lastLog = ""
        let job = cases[i].steps[n].job
        process = launch(arguments(cases[i], job, installation), onData: nil, onLine: { [weak self] line in
            self?.read(line, id)
        }) { [weak self] status, errors in
            guard let self, let i = self.index(id) else { return }
            self.process = nil
            let seconds = Int(Date().timeIntervalSince(self.cases[i].stepStarted ?? Date()))
            self.cases[i].steps[n].seconds = seconds
            if self.quitting { return }
            if self.cancelRequested {
                self.cancelRequested = false
                self.cases[i].steps[n].status = .failed
                self.cases[i].state = .cancelled
                self.cases[i].message = "Annulé"
                return self.finish(id)
            }
            if status == 0 {
                self.cases[i].steps[n].status = .done
            } else {
                self.cases[i].steps[n].status = .failed
                self.cases[i].steps[n].message = self.lastLog.isEmpty ? (Self.lastLine(errors) ?? "code \(status)") : self.lastLog
                if job == .segmentation {                      // nothing else makes sense without it
                    self.cases[i].state = .failed
                    self.cases[i].message = self.cases[i].steps[n].message
                    return self.finish(id)
                }
            }
            self.save()
            self.runStep(id, n + 1)
        }
        save()
    }

    /// A line of a script's output: segment.py's PROGRES {json}, or a log line "[hh:mm:ss] ...".
    private func read(_ line: String, _ id: UUID) {
        guard let i = index(id) else { return }
        if line.hasPrefix("PROGRES "), let data = line.dropFirst(8).data(using: .utf8),
           let info = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            let stage = info["etape"] as? String ?? ""
            cases[i].reportedFraction = info["fraction"] as? Double
            cases[i].reportedRemaining = (info["restant_s"] as? NSNumber)?.doubleValue ?? cases[i].reportedRemaining
            cases[i].reportedAt = Date()
            cases[i].stage = ["lecture": "Lecture du DICOM", "preparation": "Préparation du volume",
                              "segmentation": "Segmentation IA", "ecriture": "Écriture du .nrrd",
                              "termine": "Segmentation écrite"][stage] ?? stage
            if let out = info["sortie"] as? String { cases[i].output = out }
            if let message = info["message"] as? String { lastLog = message }
            return
        }
        var text = line.trimmingCharacters(in: .whitespaces)
        if text.hasPrefix("["), let end = text.firstIndex(of: "]") {
            text = String(text[text.index(after: end)...]).trimmingCharacters(in: .whitespaces)
        }
        if !text.isEmpty { lastLog = text }
    }

    private func finish(_ id: UUID) {
        process = nil
        runningID = nil
        if let i = index(id) {
            if cases[i].state == .running { cases[i].state = .done }
            cases[i].finished = Date()
            cases[i].stage = ""
            let c = cases[i]
            if c.state == .done { listFiles(id) }
            switch c.state {
            case .done:
                let failed = c.steps.filter { $0.status == .failed }.map(\.job.label)
                notify(c.name, failed.isEmpty ? "Segmentation prête" : "Segmentation prête (échec : \(failed.joined(separator: ", ")))")
            case .failed: notify(c.name, "Échec : \(c.message)")
            default: break
            }
        }
        save()
        pump()
    }

    private func listFiles(_ id: UUID) {
        guard let scan = cases.first(where: { $0.id == id }) else { return }
        DispatchQueue.global(qos: .utility).async {
            let files = resultFiles(of: scan)
            DispatchQueue.main.async {
                guard let i = self.index(id) else { return }
                self.cases[i].files = files
                self.save()
            }
        }
    }

    // MARK: - Processes

    /// Runs one of the segmentation scripts with the installed Python. Lines of stdout go to onLine (on the main
    /// thread, in order), stderr is kept for the error message; onExit gets the exit status.
    private func launch(_ args: [String], onData: ((Data) -> Void)?, onLine: ((String) -> Void)?,
                        onExit: @escaping (Int32, String) -> Void) -> Process? {
        guard let installation else { return nil }
        let process = Process()
        process.executableURL = installation.python
        process.arguments = args
        process.currentDirectoryURL = installation.segmentation
        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        process.environment = env
        let out = Pipe(), err = Pipe()
        process.standardOutput = out
        process.standardError = err
        let lines = LineBuffer(), errors = LineBuffer()
        func deliver(_ data: Data) {
            if let onData { DispatchQueue.main.async { onData(data) } }
            if let onLine {
                for line in lines.feed(data) { DispatchQueue.main.async { onLine(line) } }
            }
        }
        out.fileHandleForReading.readabilityHandler = { deliver($0.availableData) }
        err.fileHandleForReading.readabilityHandler = { _ = errors.feed($0.availableData) }
        process.terminationHandler = { finished in
            out.fileHandleForReading.readabilityHandler = nil
            err.fileHandleForReading.readabilityHandler = nil
            deliver(out.fileHandleForReading.readDataToEndOfFile())
            if let onLine { for line in lines.flush() { DispatchQueue.main.async { onLine(line) } } }
            _ = errors.feed(err.fileHandleForReading.readDataToEndOfFile())
            let status = finished.terminationStatus, tail = (errors.kept + errors.flush()).joined(separator: "\n")
            DispatchQueue.main.async { onExit(status, tail) }
        }
        do {
            try process.run()
        } catch {
            DispatchQueue.main.async { onExit(-1, error.localizedDescription) }
            return nil
        }
        return process
    }

    /// The script and the processes it started (the AI tools run their own Python).
    private func stop(_ process: Process) {
        let children = Process()
        children.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
        children.arguments = ["-TERM", "-P", String(process.processIdentifier)]
        try? children.run()
        children.waitUntilExit()
        process.terminate()
    }

    private static func lastLine(_ text: String) -> String? {
        text.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }
            .last { !$0.isEmpty && !$0.hasPrefix("WARNING") && !$0.contains("%|") }
    }

    // MARK: - Mac awake, notifications, saving

    private func updateActivity() {
        let busy = runningID != nil || (!paused && cases.contains { $0.state == .waiting })
        if keepAwake && busy {
            if activity == nil {
                activity = ProcessInfo.processInfo.beginActivity(options: .userInitiated,
                                                                 reason: "Segmentation des CBCT de la file")
            }
        } else if let activity {
            ProcessInfo.processInfo.endActivity(activity)
            self.activity = nil
        }
    }

    private func notify(_ title: String, _ message: String) {
        func quoted(_ s: String) -> String { "\"" + s.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"") + "\"" }
        let script = Process()
        script.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        script.arguments = ["-e", "display notification \(quoted(message)) with title \(quoted("Segmentator — " + title)) sound name \"Glass\""]
        try? script.run()
    }

    func save() {
        try? FileManager.default.createDirectory(at: Self.folder, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = .prettyPrinted
        if let data = try? encoder.encode(Saved(cases: cases, keepAwake: keepAwake)) {
            try? data.write(to: Self.saveFile, options: .atomic)
        }
    }

    private func load() {
        guard let data = try? Data(contentsOf: Self.saveFile),
              let saved = try? JSONDecoder().decode(Saved.self, from: data) else { return }
        cases = saved.cases
        keepAwake = saved.keepAwake
        // older queue files: list the results of finished scans once, in the background
        for c in cases where c.state == .done && c.files.isEmpty { listFiles(c.id) }
    }
}

/// Bytes -> complete lines (split on \n and \r: tqdm redraws with \r), keeping the last few for error messages.
final class LineBuffer {
    private var pending = Data()
    private let lock = NSLock()
    private(set) var kept: [String] = []

    func feed(_ data: Data) -> [String] {
        lock.lock()
        defer { lock.unlock() }
        pending.append(data)
        var lines: [String] = []
        while let cut = pending.firstIndex(where: { $0 == 0x0A || $0 == 0x0D }) {
            let line = String(decoding: pending[pending.startIndex..<cut], as: UTF8.self)
            pending.removeSubrange(pending.startIndex...cut)
            if !line.isEmpty { lines.append(line) }
        }
        kept = Array((kept + lines).suffix(20))
        return lines
    }

    func flush() -> [String] {
        lock.lock()
        defer { lock.unlock() }
        let rest = String(decoding: pending, as: UTF8.self)
        pending.removeAll()
        return rest.isEmpty ? [] : [rest]
    }
}
