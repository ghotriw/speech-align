// SwiftAlign FOLDER...: aligns source.wav with text.txt (made by benchmarks/swift/buckeye.py) and writes
// swift.tsv: the UTF-16 place, start and end of every word.
import Foundation
import ForcedAlignment
import ForcedAlignmentApple
import ForcedAlignmentESpeak

for path in CommandLine.arguments.dropFirst() {
    let folder = URL(filePath: path)
    let text = try String(contentsOf: folder.appending(path: "text.txt"), encoding: .utf8)
    let start = ContinuousClock.now
    let aligner = ForcedAligner(reference: ESpeakSynthesizer(), recognizer: AppleRecognizer())
    let result = try await aligner.align(audio: folder.appending(path: "source.wav"), text: text)
    let lines = result.words.map { "\($0.range.location)\t\($0.start)\t\($0.end)" }
    try lines.joined(separator: "\n").write(to: folder.appending(path: "swift.tsv"), atomically: true, encoding: .utf8)
    print(folder.lastPathComponent, ContinuousClock.now - start, result.recognition)
}
