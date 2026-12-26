// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "SwiftAlign", platforms: [.macOS(.v26)],
    dependencies: [.package(url: "https://github.com/ghotriw/swift-forced-alignment", exact: "0.1.0")],
    targets: [
        .executableTarget(
            name: "SwiftAlign",
            dependencies: [
                .product(name: "ForcedAlignment", package: "swift-forced-alignment"),
                .product(name: "ForcedAlignmentApple", package: "swift-forced-alignment"),
                .product(name: "ForcedAlignmentESpeak", package: "swift-forced-alignment"),
            ])
    ])
