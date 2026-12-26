package bench.npu

import android.os.Build

enum class Engine { CPU, SNAPDRAGON_NPU }

/** One model on one engine. */
data class Test(val id: String, val title: String, val model: String, val engine: Engine) {
    /** "wav2vec2" or "conformer". */
    val kind get() = model.substringBefore('-')
}

val isSnapdragon: Boolean
    get() = Build.VERSION.SDK_INT >= 31 && Build.SOC_MANUFACTURER in listOf("QTI", "Qualcomm") ||
        Build.HARDWARE == "qcom"

val tests = listOf(
    Test("wav2vec2-npu", "wav2vec2, Snapdragon NPU", "wav2vec2-fp32", Engine.SNAPDRAGON_NPU),
    Test("wav2vec2-cpu", "wav2vec2, CPU", "wav2vec2-int8", Engine.CPU),
    Test("conformer-npu", "Conformer, Snapdragon NPU", "conformer-fp32", Engine.SNAPDRAGON_NPU),
    Test("conformer-cpu", "Conformer, CPU", "conformer-int8", Engine.CPU),
)

/** The tests this phone can run. */
fun testsHere(all: Boolean) = tests.filter { all || isSnapdragon || it.engine != Engine.SNAPDRAGON_NPU }
