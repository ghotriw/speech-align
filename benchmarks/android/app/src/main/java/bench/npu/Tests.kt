package bench.npu

import android.os.Build

enum class Engine { CPU, SNAPDRAGON_NPU }

/** One model on one engine. */
data class Test(val id: String, val title: String, val model: String, val engine: Engine)

val isSnapdragon: Boolean
    get() = Build.VERSION.SDK_INT >= 31 && Build.SOC_MANUFACTURER in listOf("QTI", "Qualcomm") ||
        Build.HARDWARE == "qcom"

val tests = listOf(
    Test("conformer-npu", "Conformer, Snapdragon NPU", "conformer-npu", Engine.SNAPDRAGON_NPU),
    Test("conformer-cpu", "Conformer, CPU", "conformer-int8", Engine.CPU),
)

/** The tests this phone can run. */
fun testsHere(all: Boolean) = tests.filter { all || isSnapdragon || it.engine != Engine.SNAPDRAGON_NPU }
