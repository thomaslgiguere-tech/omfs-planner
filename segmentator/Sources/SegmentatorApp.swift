// Segmentator: drop CBCT exports, get .nrrd segmentations next to them, one after the other.
import AppKit
import SwiftUI

extension Color {
    static let brand = Color(red: 0.039, green: 0.490, blue: 0.541)      // #0a7d8a, as in the mock-up
}

@main
struct SegmentatorApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    private let queue = ScanQueue.shared      // no @State: a macro whose plugin comes only with Xcode

    var body: some Scene {
        Window("Segmentator - App pour Résident en Maxillo à Ulaval", id: "main") {
            ContentView()
                .environment(queue)
                .frame(minWidth: 900, minHeight: 580)
                .tint(.brand)
        }
        .defaultSize(width: 1000, height: 640)
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    /// The window can be closed: the queue keeps running (the app stays in the Dock).
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        let queue = ScanQueue.shared
        guard queue.isRunning else { return .terminateNow }
        let alert = NSAlert()
        alert.messageText = "Un scan est en cours de segmentation"
        alert.informativeText = "Quitter l'arrête. Il recommencera depuis le début au prochain lancement de Segmentator, "
            + "avec le reste de la file."
        alert.addButton(withTitle: "Continuer")
        alert.addButton(withTitle: "Quitter quand même")
        return alert.runModal() == .alertFirstButtonReturn ? .terminateCancel : .terminateNow
    }

    func applicationWillTerminate(_ notification: Notification) {
        ScanQueue.shared.stopForQuit()
    }
}
