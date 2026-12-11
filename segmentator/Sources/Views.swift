// The screens of the mock-up: drop zone, series and options, progress, results; the queue in the sidebar.
import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @Environment(ScanQueue.self) private var queue

    var body: some View {
        @Bindable var queue = queue
        NavigationSplitView {
            Sidebar()
                .navigationSplitViewColumnWidth(min: 260, ideal: 290, max: 360)
        } detail: {
            Group {
                if queue.installation == nil {
                    MissingInstallView()
                } else if let id = queue.selection, let c = queue.cases.first(where: { $0.id == id }) {
                    CaseView(scan: c)
                } else {
                    DropView(targeted: queue.dropTargeted)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(Color(nsColor: .windowBackgroundColor))
        }
        .onDrop(of: [.fileURL], isTargeted: $queue.dropTargeted) { providers in
            for provider in providers {
                _ = provider.loadObject(ofClass: URL.self) { url, _ in
                    if let url { DispatchQueue.main.async { queue.add([url]) } }
                }
            }
            return true
        }
    }
}

/// "Choisir…": files and folders, several at once.
@MainActor func chooseScans(_ queue: ScanQueue) {
    let panel = NSOpenPanel()
    panel.canChooseFiles = true
    panel.canChooseDirectories = true
    panel.allowsMultipleSelection = true
    panel.prompt = "Ajouter à la file"
    panel.message = "Dossier DICOM ou export de l'hôpital, une coupe ou le DICOMDIR, ou un volume .nrrd / .nii"
    if panel.runModal() == .OK { queue.add(panel.urls) }
}

// MARK: - Sidebar: the queue

struct Sidebar: View {
    @Environment(ScanQueue.self) private var queue

    var body: some View {
        @Bindable var queue = queue
        VStack(spacing: 0) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("File d'attente").font(.headline)
                    Text(queue.cases.isEmpty ? "vide" : "\(queue.cases.count) scan\(queue.cases.count > 1 ? "s" : "") · un à la fois")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                Button("+ Ajouter") { chooseScans(queue) }
            }
            .padding(.horizontal, 14).padding(.top, 12).padding(.bottom, 8)

            List(selection: $queue.selection) {
                ForEach(queue.cases) { c in
                    CaseRow(scan: c, now: queue.now)
                        .tag(c.id)
                        .contextMenu {
                            if [.failed, .cancelled, .done].contains(c.state) {
                                Button("Relancer") { queue.retry(c.id) }
                            }
                            if c.state == .ready {
                                Button("Démarrer") { queue.start(c.id) }
                            }
                            if c.state == .waiting {
                                Button("Sortir de la file") { queue.cancel(c.id) }
                            }
                            if c.state == .running {
                                Button("Annuler ce scan") { queue.cancel(c.id) }
                            }
                            if c.state != .running {
                                Button("Retirer de la liste") { queue.remove(c.id) }
                            }
                        }
                }
            }
            .listStyle(.sidebar)

            if queue.readyCount > 0 {
                Button(queue.readyCount == 1 ? "Démarrer le scan prêt" : "Démarrer les \(queue.readyCount) scans prêts") {
                    queue.startAllReady()
                }
                .buttonStyle(.borderedProminent)
                .frame(maxWidth: .infinity)
                .padding(.horizontal, 10).padding(.bottom, 8)
                .help("Chacun avec la série recommandée et ses options, l'un après l'autre")
            }

            Text("Glisse d'autres CBCT ici")
                .font(.caption).foregroundStyle(.secondary)
                .frame(maxWidth: .infinity).padding(.vertical, 12)
                .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(style: StrokeStyle(lineWidth: 1.5, dash: [5])).foregroundStyle(.tertiary))
                .padding(.horizontal, 10).padding(.bottom, 10)

            Divider()
            VStack(alignment: .leading, spacing: 8) {
                if let end = queue.finishTime {
                    Text("Tout sera fini vers \(end.formatted(date: .omitted, time: .shortened))").font(.callout.weight(.semibold))
                } else if !queue.cases.isEmpty {
                    Text("Rien en attente").font(.callout.weight(.semibold))
                }
                Toggle("Garder le Mac éveillé jusqu'à la fin", isOn: $queue.keepAwake)
                    .toggleStyle(.checkbox).font(.caption)
                Button(queue.paused ? "Reprendre la file" : "Mettre la file en pause") { queue.paused.toggle() }
                    .controlSize(.small)
                    .help("En pause, le scan en cours se termine, puis plus rien ne démarre")
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(14)
        }
    }
}

struct CaseRow: View {
    let scan: ScanCase
    let now: Date

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 8) {
                Circle().fill(dot).frame(width: 9, height: 9)
                Text(scan.name).font(.body.weight(.semibold)).lineLimit(1)
                Spacer()
                Text(right).font(.caption).foregroundStyle(.secondary)
            }
            if scan.state == .running {
                ProgressView(value: scan.progress(now: now).0).controlSize(.small)
            }
            Text(status).font(.caption).foregroundStyle(.secondary).lineLimit(1).padding(.leading, 17)
        }
        .padding(.vertical, 4)
    }

    private var dot: Color {
        switch scan.state {
        case .done: .green
        case .running: .brand
        case .failed: .red
        case .cancelled: .orange
        case .ready: .yellow
        case .waiting, .inspecting: .gray.opacity(0.5)
        }
    }

    private var right: String {
        switch scan.state {
        case .running: duration(scan.progress(now: now).1)
        case .ready, .waiting: duration(scan.totalEstimate)
        case .done:
            if let start = scan.started, let end = scan.finished { elapsed(end.timeIntervalSince(start)) } else { "" }
        default: ""
        }
    }

    private var status: String {
        switch scan.state {
        case .inspecting: "Lecture de l'export…"
        case .ready: "Prêt · choisis la série, puis Démarrer"
        case .waiting:
            (scan.precise ? "En attente · Précis" : "En attente · Rapide")
                + (scan.plannedJobs.count > 1 ? " + \(scan.plannedJobs.count - 1) en plus" : "")
        case .running: "\(scan.stage) · \(Int(scan.progress(now: now).0 * 100)) %"
        case .done:
            scan.steps.contains { $0.status == .failed } ? "Terminé, avec un échec" : "Terminé"
        case .failed: "Échec : \(scan.message)"
        case .cancelled: scan.message.isEmpty ? "Annulé" : scan.message
        }
    }
}

// MARK: - Screen 1: drop

struct DropView: View {
    @Environment(ScanQueue.self) private var queue
    let targeted: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 20) {
            VStack(alignment: .leading, spacing: 6) {
                Text("Segmenter des CBCT").font(.title.bold())
                Text("Le résultat est un fichier .nrrd à côté de l'export, à ouvrir dans OMFS Planner (Nouveau cas ou Segmentation).")
                    .foregroundStyle(.secondary)
            }
            VStack(spacing: 14) {
                Image(systemName: "square.and.arrow.down").font(.system(size: 46, weight: .light)).foregroundStyle(Color.brand)
                Text("Glisse un ou plusieurs CBCT ici").font(.title3.weight(.semibold))
                Text("Dossier DICOM, export de l'hôpital (DICOMDIR, fichiers sans extension),\nune coupe, ou un volume .nrrd / .nii")
                    .font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center)
                Button("Choisir…") { chooseScans(queue) }.padding(.top, 4)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(RoundedRectangle(cornerRadius: 14).fill(targeted ? Color.brand.opacity(0.08) : Color(nsColor: .controlBackgroundColor)))
            .overlay(RoundedRectangle(cornerRadius: 14).strokeBorder(Color.brand, style: StrokeStyle(lineWidth: 2, dash: [7])))
            if let installation = queue.installation {
                Label("Installation IA trouvée : \(abbreviated(installation.segmentation))", systemImage: "checkmark")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .padding(32)
    }
}

struct MissingInstallView: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label("Installation IA introuvable", systemImage: "exclamationmark.triangle").font(.title2.bold())
            Text("Segmentator utilise les outils d'IA d'OMFS Planner, installés une seule fois par ordinateur (le modèle "
                 + "n'est jamais téléchargé deux fois, ~15 Go). Pour les installer, colle cette ligne dans le Terminal :")
                .foregroundStyle(.secondary)
            Text("curl -fsSL https://raw.githubusercontent.com/thomaslgiguere-tech/omfs-planner/main/tools/install_segmentator.sh | sh")
                .font(.system(.callout, design: .monospaced)).textSelection(.enabled)
                .padding(10).background(RoundedRectangle(cornerRadius: 8).fill(Color(nsColor: .controlBackgroundColor)))
            Text("Ou, si OMFS Planner est déjà là : dans Blender, OMFS > Installation et mises à jour > « Installer ce qui manque ».")
                .foregroundStyle(.secondary)
            Text("Puis rouvre Segmentator.").foregroundStyle(.secondary)
        }
        .frame(maxWidth: 560).padding(40)
    }
}

func abbreviated(_ url: URL) -> String {
    (url.path as NSString).abbreviatingWithTildeInPath
}

// MARK: - A scan

struct CaseView: View {
    let scan: ScanCase

    var body: some View {
        switch scan.state {
        case .inspecting:
            VStack(spacing: 12) {
                ProgressView()
                Text("Lecture de l'export : recherche des séries…").foregroundStyle(.secondary)
            }
        case .ready, .waiting: SetupView(scan: scan)
        case .running: RunView(scan: scan)
        case .done: DoneView(scan: scan)
        case .failed, .cancelled: StoppedView(scan: scan)
        }
    }
}

// MARK: - Screen 2: series and options

struct SetupView: View {
    @Environment(ScanQueue.self) private var queue
    let scan: ScanCase

    var body: some View {
        HStack(alignment: .top, spacing: 24) {
            VStack(alignment: .leading, spacing: 12) {
                VStack(alignment: .leading, spacing: 3) {
                    Text(scan.name).font(.caption).foregroundStyle(.secondary)
                    Text("Quelle série segmenter ?").font(.title2.bold())
                    Text(explanation).font(.callout).foregroundStyle(.secondary)
                }
                ScrollView {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 160), spacing: 10)], spacing: 10) {
                        ForEach(usable) { s in
                            SeriesCard(series: s, selected: s.id == scan.seriesID)
                                .onTapGesture { queue.update(scan.id) { $0.seriesID = s.id } }
                        }
                    }
                    let dropped = scan.series.count - usable.count
                    if dropped > 0 {
                        Text("+ \(dropped) série\(dropped > 1 ? "s" : "") écartée\(dropped > 1 ? "s" : "") : localisateur, page de protocole, rapport de dose…")
                            .font(.caption).foregroundStyle(.secondary).frame(maxWidth: .infinity, alignment: .leading).padding(.top, 6)
                    }
                }
            }
            Divider()
            OptionsView(scan: scan).frame(width: 230)
        }
        .padding(24)
    }

    private var usable: [SeriesInfo] {
        let good = scan.series.filter(\.usable)
        return good.isEmpty ? scan.series : good
    }

    private var explanation: String {
        if scan.isVolumeFile { return "Un volume .nrrd / .nii : une seule série, rien à choisir." }
        if scan.series.count <= 1 { return "Une seule série dans l'export." }
        return "\(scan.series.count) séries dans l'export. La coupe osseuse est choisie d'avance ; clique une autre vignette pour la remplacer."
    }
}

struct SeriesCard: View {
    let series: SeriesInfo
    let selected: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            ZStack(alignment: .topLeading) {
                Rectangle().fill(.black)
                if let path = series.preview, let image = NSImage(contentsOfFile: path) {
                    Image(nsImage: image).resizable().interpolation(.high).scaledToFit()
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
                if series.recommended {
                    Text("Recommandée").font(.caption2.weight(.semibold)).foregroundStyle(.white)
                        .padding(.horizontal, 6).padding(.vertical, 2)
                        .background(RoundedRectangle(cornerRadius: 4).fill(Color.brand)).padding(6)
                }
            }
            .frame(height: 120).clipShape(RoundedRectangle(cornerRadius: 6))
            Text(series.label).font(.caption).lineLimit(2).fixedSize(horizontal: false, vertical: true)
        }
        .padding(6)
        .background(RoundedRectangle(cornerRadius: 9).fill(Color(nsColor: .controlBackgroundColor)))
        .overlay(RoundedRectangle(cornerRadius: 9).strokeBorder(selected ? Color.brand : Color.gray.opacity(0.25), lineWidth: selected ? 2 : 1))
        .contentShape(Rectangle())
    }
}

struct OptionsView: View {
    @Environment(ScanQueue.self) private var queue
    let scan: ScanCase

    var body: some View {
        let installation = queue.installation
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 6) {
                Text("Mode").font(.subheadline.weight(.semibold)).foregroundStyle(.secondary)
                Picker("Mode", selection: bind(\.precise)) {
                    Text("Précis").tag(true)
                    Text("Rapide").tag(false)
                }
                .pickerStyle(.segmented).labelsHidden()
                Text("Précis : ≈ 30 min, le volume vu 8 fois en miroir. Rapide : ≈ 3 min.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            VStack(alignment: .leading, spacing: 8) {
                Text("En plus de la segmentation").font(.subheadline.weight(.semibold)).foregroundStyle(.secondary)
                Toggle("Repères céphalométriques (IA, ≈ 15 min)", isOn: bind(\.landmarks)).disabled(installation?.hasLandmarks != true)
                Toggle("Peau", isOn: bind(\.skin)).disabled(installation?.hasAnatomy != true)
                Toggle("Voies aériennes", isOn: bind(\.airway)).disabled(installation?.hasAnatomy != true)
            }
            .toggleStyle(.checkbox)
            VStack(alignment: .leading, spacing: 4) {
                Text("Enregistré à côté de l'export").font(.subheadline.weight(.semibold)).foregroundStyle(.secondary)
                Text(abbreviated(scan.resultFolder)).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
            }
            Spacer()
            Text("Durée estimée : \(duration(scan.totalEstimate))").font(.caption).foregroundStyle(.secondary)
            if scan.state == .ready {
                Button { queue.start(scan.id) } label: {
                    Text("Démarrer").font(.headline).frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent).controlSize(.large)
                .disabled(!scan.isVolumeFile && scan.seriesID == nil)
                Button("Retirer de la liste") { queue.remove(scan.id) }
            } else {
                Text(position).font(.callout.weight(.semibold))
                Text("Série et options modifiables jusqu'à son tour.").font(.caption).foregroundStyle(.secondary)
                Button("Sortir de la file") { queue.cancel(scan.id) }
            }
        }
    }

    private var position: String {
        let waiting = queue.cases.filter { $0.state == .waiting || $0.state == .running }
        let n = (waiting.firstIndex { $0.id == scan.id } ?? 0) + 1
        return queue.paused ? "File en pause" : (n == 1 ? "Démarre dans un instant" : "En attente : \(n)ᵉ de la file")
    }

    private func bind(_ key: WritableKeyPath<ScanCase, Bool>) -> Binding<Bool> {
        Binding(get: { scan[keyPath: key] }, set: { value in queue.update(scan.id) { $0[keyPath: key] = value } })
    }
}

// MARK: - Screen 3: running

struct RunView: View {
    @Environment(ScanQueue.self) private var queue
    let scan: ScanCase

    var body: some View {
        let (fraction, remaining) = scan.progress(now: queue.now)
        VStack(alignment: .leading, spacing: 20) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 4) {
                    Text("\(scan.name) · mode \(scan.precise ? "Précis" : "Rapide")").font(.callout).foregroundStyle(.secondary)
                    Text(remaining < 60 ? "Moins d'une minute" : "Environ \(duration(remaining).dropFirst(2)) restantes")
                        .font(.title.bold())
                }
                Spacer()
                Button("Annuler ce scan") { queue.cancel(scan.id) }
            }
            VStack(alignment: .leading, spacing: 6) {
                ProgressView(value: fraction)
                HStack {
                    Text(scan.stage)
                    Spacer()
                    Text("\(Int(fraction * 100)) %")
                }
                .font(.caption).foregroundStyle(.secondary)
            }
            StepList(scan: scan)
            Spacer()
            Text("Tu peux fermer la fenêtre : la file continue, et une notification t'avertit à chaque scan terminé.")
                .font(.caption).foregroundStyle(.secondary)
        }
        .padding(32)
    }
}

struct StepList: View {
    let scan: ScanCase

    var body: some View {
        VStack(spacing: 0) {
            ForEach(Array(scan.steps.enumerated()), id: \.element.id) { n, step in
                if n > 0 { Divider() }
                HStack(spacing: 12) {
                    icon(step.status).frame(width: 20)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(step.job.label).fontWeight(step.status == .running ? .semibold : .regular)
                            .foregroundStyle(step.status == .pending ? .secondary : .primary)
                        if !step.message.isEmpty {
                            Text(step.message).font(.caption).foregroundStyle(.red).lineLimit(2)
                        }
                    }
                    Spacer()
                    Text(step.seconds.map { elapsed(Double($0)) } ?? (step.status == .running ? "en cours" : ""))
                        .font(.caption).foregroundStyle(.secondary)
                }
                .padding(.horizontal, 16).padding(.vertical, 10)
            }
        }
        .background(RoundedRectangle(cornerRadius: 10).fill(Color(nsColor: .controlBackgroundColor)))
        .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.gray.opacity(0.2)))
    }

    @ViewBuilder private func icon(_ status: StepStatus) -> some View {
        switch status {
        case .done: Image(systemName: "checkmark.circle.fill").foregroundStyle(Color.brand)
        case .running: ProgressView().controlSize(.small)
        case .failed: Image(systemName: "xmark.circle.fill").foregroundStyle(.red)
        case .pending: Image(systemName: "circle").foregroundStyle(.tertiary)
        }
    }
}

// MARK: - Screen 4: done, or stopped

struct DoneView: View {
    let scan: ScanCase

    var body: some View {
        VStack(alignment: .leading, spacing: 20) {
            HStack(spacing: 14) {
                Image(systemName: "checkmark.circle.fill").font(.system(size: 40)).foregroundStyle(Color.brand)
                VStack(alignment: .leading, spacing: 3) {
                    Text("Segmentation terminée").font(.title.bold())
                    Text(summary).font(.callout).foregroundStyle(.secondary)
                }
            }
            VStack(spacing: 0) {
                ForEach(Array(files.enumerated()), id: \.offset) { n, file in
                    if n > 0 { Divider() }
                    HStack(spacing: 12) {
                        Image(systemName: "doc").foregroundStyle(.secondary)
                        Text(file.lastPathComponent)
                        Spacer()
                        Text(size(file)).font(.caption).foregroundStyle(.secondary)
                    }
                    .padding(.horizontal, 16).padding(.vertical, 9)
                }
            }
            .background(RoundedRectangle(cornerRadius: 10).fill(Color(nsColor: .controlBackgroundColor)))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.gray.opacity(0.2)))
            ForEach(scan.steps.filter { $0.status == .failed }) { step in
                Label("\(step.job.label) : \(step.message)", systemImage: "xmark.circle").foregroundStyle(.red).font(.callout)
            }
            Text("Dans Blender : Nouveau cas, choisis le même export. La segmentation est retrouvée à côté et n'est pas refaite.")
                .font(.callout).padding(12).frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 10).fill(Color.brand.opacity(0.1)))
            Spacer()
            HStack {
                Spacer()
                Button("Afficher dans le Finder") {
                    if let first = files.first { NSWorkspace.shared.activateFileViewerSelecting([first]) }
                    else { NSWorkspace.shared.open(scan.resultFolder) }
                }
                .buttonStyle(.borderedProminent)
            }
        }
        .padding(32)
    }

    private var summary: String {
        var parts: [String] = []
        if let start = scan.started, let end = scan.finished { parts.append(elapsed(end.timeIntervalSince(start))) }
        parts.append("mode \(scan.precise ? "Précis" : "Rapide")")
        return parts.joined(separator: " · ")
    }

    /// The files this scan wrote: <base>_... next to the export.
    private var files: [URL] {
        let folder = scan.output.map { URL(fileURLWithPath: $0).deletingLastPathComponent() } ?? scan.resultFolder
        let base = scan.output.map { URL(fileURLWithPath: $0).lastPathComponent.replacingOccurrences(of: "_segmentation.seg.nrrd", with: "") } ?? scan.name
        let all = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        return all.filter { $0.lastPathComponent.hasPrefix(base + "_") }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    private func size(_ url: URL) -> String {
        let bytes = (try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        return ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file)
    }
}

struct StoppedView: View {
    @Environment(ScanQueue.self) private var queue
    let scan: ScanCase

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Label(scan.state == .failed ? "La segmentation a échoué" : "Scan annulé",
                  systemImage: scan.state == .failed ? "xmark.octagon" : "stop.circle")
                .font(.title.bold()).foregroundStyle(scan.state == .failed ? .red : .orange)
            Text(scan.name).font(.callout).foregroundStyle(.secondary)
            if !scan.message.isEmpty {
                Text(scan.message).textSelection(.enabled)
            }
            if !scan.steps.isEmpty { StepList(scan: scan) }
            Spacer()
            HStack {
                Spacer()
                Button("Retirer de la liste") { queue.remove(scan.id) }
                Button("Relancer") { queue.retry(scan.id) }.buttonStyle(.borderedProminent)
            }
        }
        .padding(32)
    }
}
