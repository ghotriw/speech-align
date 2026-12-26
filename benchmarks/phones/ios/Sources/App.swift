import CoreML
import SwiftUI

/// Aligns a recording once and ends, so that the peak of memory is that of one run:
///
///     devicectl device process launch --console ... io.github.ghotriw.AlignBench short onnx 5 1 4
///     devicectl device process launch --console ... io.github.ghotriw.AlignBench short cycles
///     devicectl device process launch --console ... io.github.ghotriw.AlignBench short coreml
///     devicectl device process launch --console ... io.github.ghotriw.AlignBench short coreml-plan ne
@main
struct AlignBench: App {
    @State private var status = "Running…"

    var body: some Scene {
        WindowGroup {
            Text(status).font(.title2.monospaced()).padding().task {
                UIApplication.shared.isIdleTimerDisabled = true
                let arguments = Array(CommandLine.arguments.dropFirst())
                guard arguments.count >= 2 else {
                    status = "Start it from the Mac."
                    return
                }
                status = arguments.joined(separator: " ")
                let line = await Task.detached(priority: .userInitiated) { await measure(arguments) }.value
                print("RESULT " + line)
                exit(0)
            }
        }
    }
}

/// Thermal states and the seconds they began at.
private final class Heat: @unchecked Sendable {
    private let lock = NSLock()
    private let start = ContinuousClock.now
    private var states: [(Double, Int)] = []

    init() {
        note()
        NotificationCenter.default.addObserver(
            forName: ProcessInfo.thermalStateDidChangeNotification, object: nil, queue: nil
        ) { [weak self] _ in self?.note() }
    }

    private func note() {
        let state = ProcessInfo.processInfo.thermalState.rawValue
        lock.withLock { states.append(((ContinuousClock.now - start) / .seconds(1), state)) }
    }

    var report: String {
        let names = ["nominal", "fair", "serious", "critical"]
        return lock.withLock { states.map { "\"\(names[$0.1]) \(Int($0.0)) s\"" }.joined(separator: ", ") }
    }
}

/// Memory the system counts against the app, now and at most, in MiB.
private func footprint() -> (now: Int, peak: Int) {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    _ = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return (Int(info.phys_footprint) >> 20, Int(info.ledger_phys_footprint_peak) >> 20)
}

private func measure(_ arguments: [String]) async -> String {
    let fixtures = Bundle.main.bundleURL.appending(path: "Fixtures")
    let audio = fixtures.appending(path: arguments[0] + ".mp3")
    let text = fixtures.appending(path: arguments[0] + ".txt")
    let output = URL.documentsDirectory.appending(path: arguments.joined(separator: "-") + ".tsv")
    let before = footprint().now
    let heat = Heat()
    var report: String
    if arguments[1] == "coreml" {
        report = rust(fixtures.appending(path: "conformer.mlmodelc"), audio, text, output, 5, 1, 0)
    } else if arguments[1] == "coreml-plan", arguments.count == 3 {
        report = await plan(fixtures.appending(path: "conformer.mlmodelc"), units: arguments[2])
    } else if arguments[1] == "cycles" {
        report = cycles(model: fixtures.appending(path: "conformer.mlmodelc"), audio, text, output)
    } else if arguments[1] == "onnx", arguments.count == 5, let window = Float(arguments[2]),
        let context = Float(arguments[3]), let threads = Int(arguments[4])
    {
        report = rust(
            fixtures.appending(path: "conformer.onnx"), audio, text, output, window, context, threads)
    } else {
        return "{\"error\": \"unknown arguments\"}"
    }
    // Freed memory is given back a moment later.
    try? await Task.sleep(for: .seconds(1))
    let memory = footprint()
    return "{\"run\": \"\(arguments.joined(separator: " "))\", \(report), \"before\": \(before), "
        + "\"peak\": \(memory.peak), \"after\": \(memory.now), \"heat\": [\(heat.report)]}"
}

/// Aligns with a model that the Rust library runs. It chooses the size of the window of a Core ML model itself.
private func rust(
    _ model: URL, _ audio: URL, _ text: URL, _ output: URL, _ window: Float, _ context: Float, _ threads: Int
) -> String {
    let result = phone_bench_run(model.path, audio.path, text.path, output.path, window, context, threads)!
    defer { phone_bench_free(result) }
    return String(cString: result)
}

/// Loads the model, uses it and frees it five times: does the memory grow?
private func cycles(model: URL, _ audio: URL, _ text: URL, _ output: URL) -> String {
    let held = (0..<5).map { _ in
        _ = rust(model, audio, text, output, 5, 1, 4)
        return footprint().now
    }
    return "\"held\": \(held)"
}

private func configuration(_ units: String) -> MLModelConfiguration {
    let result = MLModelConfiguration()
    let all: [String: MLComputeUnits] = [
        "ne": .cpuAndNeuralEngine, "gpu": .cpuAndGPU, "cpu": .cpuOnly, "all": .all,
    ]
    result.computeUnits = all[units] ?? .all
    return result
}

/// How many operations, and what part of the estimated cost, every device takes.
private func plan(_ url: URL, units: String) async -> String {
    do {
        let plan = try await MLComputePlan.load(contentsOf: url, configuration: configuration(units))
        guard case .program(let program) = plan.modelStructure, let main = program.functions["main"] else {
            return "\"error\": \"not a program\""
        }
        var counts: [String: (Int, Double)] = [:]
        for operation in main.block.operations {
            guard let usage = plan.deviceUsage(for: operation) else { continue }
            let device =
                switch usage.preferred {
                case .neuralEngine: "ne"
                case .gpu: "gpu"
                case .cpu: "cpu"
                @unknown default: "other"
                }
            counts[device, default: (0, 0)].0 += 1
            counts[device, default: (0, 0)].1 += plan.estimatedCost(of: operation)?.weight ?? 0
        }
        return counts.map { String(format: "\"%@\": \"%d operations, %.0f %%\"", $0, $1.0, 100 * $1.1) }
            .joined(separator: ", ")
    } catch {
        return "\"error\": \"\("\(error)".replacingOccurrences(of: "\"", with: "'"))\""
    }
}
