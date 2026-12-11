// Draws Segmentator's icon (an axial slice with the mandible highlighted, on the app's teal) into an .iconset.
//   swift tools/make_segmentator_icon.swift segmentator/AppIcon.iconset && iconutil -c icns segmentator/AppIcon.iconset
import AppKit

let out = URL(fileURLWithPath: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "AppIcon.iconset")
try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)

func draw(_ size: CGFloat) -> NSBitmapImageRep {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(size), pixelsHigh: Int(size), bitsPerSample: 8,
                               samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                               bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let s = size / 1024
    // macOS icon grid: rounded square inset 100 px on a 1024 canvas; dark like Blender's 3D view
    let tile = NSBezierPath(roundedRect: NSRect(x: 100 * s, y: 100 * s, width: 824 * s, height: 824 * s),
                            xRadius: 185 * s, yRadius: 185 * s)
    NSGradient(starting: NSColor(red: 0.27, green: 0.29, blue: 0.31, alpha: 1),
               ending: NSColor(red: 0.13, green: 0.14, blue: 0.15, alpha: 1))!.draw(in: tile, angle: -90)
    tile.addClip()
    func rgb(_ hex: Int) -> NSColor {
        NSColor(red: CGFloat(hex >> 16 & 255) / 255, green: CGFloat(hex >> 8 & 255) / 255, blue: CGFloat(hex & 255) / 255, alpha: 1)
    }
    func shade(_ path: NSBezierPath, _ hex: Int) {        // a little light from above, as in the viewport
        NSGradient(starting: rgb(hex).blended(withFraction: 0.18, of: .white)!,
                   ending: rgb(hex).blended(withFraction: 0.25, of: .black)!)!.draw(in: path, angle: -90)
    }
    // the structures' colours of the segmentation (volume_scene.STRUCTURES)
    let maxilla = 0xE3DD90, mandible = 0xD4A1E6, upperTeeth = 0xDC9565, lowerTeeth = 0xB9DDF4
    // mandible, seen from the front: rami up the sides, chin at the bottom
    let jaw = NSBezierPath()
    jaw.move(to: NSPoint(x: 205 * s, y: 700 * s))
    jaw.line(to: NSPoint(x: 290 * s, y: 700 * s))
    jaw.curve(to: NSPoint(x: 512 * s, y: 340 * s), controlPoint1: NSPoint(x: 310 * s, y: 470 * s),
              controlPoint2: NSPoint(x: 400 * s, y: 345 * s))
    jaw.curve(to: NSPoint(x: 734 * s, y: 700 * s), controlPoint1: NSPoint(x: 624 * s, y: 345 * s),
              controlPoint2: NSPoint(x: 714 * s, y: 470 * s))
    jaw.line(to: NSPoint(x: 819 * s, y: 700 * s))
    jaw.curve(to: NSPoint(x: 512 * s, y: 190 * s), controlPoint1: NSPoint(x: 800 * s, y: 330 * s),
              controlPoint2: NSPoint(x: 700 * s, y: 190 * s))
    jaw.curve(to: NSPoint(x: 205 * s, y: 700 * s), controlPoint1: NSPoint(x: 324 * s, y: 190 * s),
              controlPoint2: NSPoint(x: 224 * s, y: 330 * s))
    jaw.close()
    shade(jaw, mandible)
    // maxilla across the top
    let upper = NSBezierPath(roundedRect: NSRect(x: 230 * s, y: 640 * s, width: 564 * s, height: 340 * s),
                             xRadius: 120 * s, yRadius: 120 * s)
    shade(upper, maxilla)
    // alveolar bone holding each row of teeth
    let lowerRidge = NSBezierPath(roundedRect: NSRect(x: 262 * s, y: 300 * s, width: 500 * s, height: 200 * s),
                                  xRadius: 60 * s, yRadius: 60 * s)
    shade(lowerRidge, mandible)
    let upperRidge = NSBezierPath(roundedRect: NSRect(x: 262 * s, y: 600 * s, width: 500 * s, height: 120 * s),
                                  xRadius: 60 * s, yRadius: 60 * s)
    shade(upperRidge, maxilla)
    // two rows of teeth meeting in occlusion, following the arch
    let count = 6
    for k in 0..<count {
        let t = (CGFloat(k) + 0.5) / CGFloat(count)
        let x = 300 + t * 424
        let drop = 34 * pow(2 * t - 1, 2)                // the arch curves up toward the back
        let top = NSBezierPath(roundedRect: NSRect(x: (x - 31) * s, y: (548 + drop) * s, width: 62 * s, height: 118 * s),
                               xRadius: 26 * s, yRadius: 26 * s)
        shade(top, upperTeeth)
        let bottom = NSBezierPath(roundedRect: NSRect(x: (x - 29) * s, y: (430 + drop) * s, width: 58 * s, height: 112 * s),
                                  xRadius: 24 * s, yRadius: 24 * s)
        shade(bottom, lowerTeeth)
    }
    NSGraphicsContext.restoreGraphicsState()
    return rep
}

for (points, scale) in [(16, 1), (16, 2), (32, 1), (32, 2), (128, 1), (128, 2), (256, 1), (256, 2), (512, 1), (512, 2)] {
    let name = scale == 1 ? "icon_\(points)x\(points).png" : "icon_\(points)x\(points)@2x.png"
    let data = draw(CGFloat(points * scale)).representation(using: .png, properties: [:])!
    try! data.write(to: out.appending(path: name))
}
print(out.path)
