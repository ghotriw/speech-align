plugins {
    id("com.android.application")
}

android {
    namespace = "bench.npu"
    compileSdk = 37
    defaultConfig {
        applicationId = "io.github.ghotriw.speechalign.benchmark"
        minSdk = 29
        targetSdk = 36
        versionCode = 3
        versionName = "2.1"
        ndk { abiFilters += "arm64-v8a" }
    }
    // The NPU's own processor reads its libraries from files, not out of the APK.
    packaging { jniLibs { useLegacyPackaging = true; excludes += setOf("**/libQnnDsp*.so", "**/libQnnGpu.so") } }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    // Signed with the debug key, so that the APK installs as it is.
    buildTypes { release { signingConfig = signingConfigs.getByName("debug") } }
    lint { checkReleaseBuilds = false }
}

dependencies {
    // With the NPU of Snapdragon (QNN) and the CPU. It brings Qualcomm's libraries along.
    implementation("androidx.core:core:1.20.0")
    implementation("com.microsoft.onnxruntime:onnxruntime-android-qnn:1.29.0")
}

val models = listOf("wav2vec2-npu.onnx", "wav2vec2-int8.onnx", "conformer-npu.onnx", "conformer-int8.onnx")
tasks.named("preBuild") {
    doFirst {
        val missing = models.filterNot { file("src/main/assets/$it").exists() }
        if (missing.isNotEmpty()) throw GradleException("No $missing in app/src/main/assets: run ./build.sh")
    }
}
