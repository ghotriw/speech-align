package bench.npu

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.OrtSession.SessionOptions
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.Binder
import android.os.Build
import android.os.PowerManager
import android.os.Process
import android.os.SystemClock
import android.system.Os
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.concurrent.thread
import kotlin.system.exitProcess
import org.json.JSONArray
import org.json.JSONObject

/** Runs the test named in the intent, writes ID.json and ends the process. */
class Worker : Service() {
    override fun onBind(intent: Intent) = Binder().also {
        val test = tests.first { it.id == intent.getStringExtra("test") }
        val started = File(filesDir, "${test.id}.started")
        // Android starts a service that crashed again; the crash is the result then.
        if (started.createNewFile()) thread(priority = Thread.MAX_PRIORITY) {
            runCatching { started.writeText("${Process.myPid()}") } // the disk may be full
            val result = JSONObject()
            try {
                Run(this, test, result, intent).run()
            } catch (error: Throwable) {
                result.put("error", "${error.javaClass.simpleName}: ${error.message}".take(1500)).put("log", ownLog())
            }
            // Whole or not at all: without a result the test counts as crashed.
            runCatching {
                val part = File(filesDir, "${test.id}.json.part")
                part.writeText(result.toString())
                part.renameTo(File(filesDir, "${test.id}.json"))
            }
            exitProcess(0)
        } else {
            exitProcess(0)
        }
    }
}

/** What ONNX Runtime and the driver complained about in this process. */
fun ownLog(pid: Int = Process.myPid()): String = runCatching {
    val lines = ProcessBuilder("logcat", "-d", "--pid=$pid", "*:W").start().inputStream.bufferedReader().readLines()
    lines.filterNot { "avc:" in it || "ziparchive" in it || "telemetry" in it || "jdwp" in it || it.startsWith("---") }.takeLast(12).joinToString("\n") { it.drop(31).take(300) }
}.getOrDefault("")

private const val KEPT_SECONDS = 5.0 // of the 7 s the model hears
private const val WARM_UP = 3
private const val MEASURED = 20
private const val MEASURED_SECONDS = 20
private const val LONG_SECONDS = 20 // the extra `seconds` changes it

private class Run(private val context: Context, private val test: Test, private val result: JSONObject, private val asked: Intent) {
    private val environment = OrtEnvironment.getEnvironment()

    fun run() {
        val model = unpack("${test.model}.onnx")
        val session = open(model)
        val inputs = inputs(session)
        val expected = shorts("${test.kind}.expected")
        val times = mutableListOf<Double>()
        var symbols = IntArray(0)
        repeat(WARM_UP) { session.run(inputs).close() }
        val limit = SystemClock.elapsedRealtime() + MEASURED_SECONDS * 1000
        while (times.size < MEASURED && (times.size < 3 || SystemClock.elapsedRealtime() < limit)) {
            val start = SystemClock.elapsedRealtimeNanos()
            session.run(inputs).use { output ->
                times += (SystemClock.elapsedRealtimeNanos() - start) / 1e6
                if (symbols.isEmpty()) symbols = best(output[0] as OnnxTensor)
            }
        }
        result.put("times", JSONArray(times.map { Math.round(it * 1000) / 1000.0 }))
        times.sort()
        val median = times[times.size / 2]
        result.put("ms", median).put("ms90", times[times.size * 9 / 10]).put("speed", KEPT_SECONDS * 1000 / median)
        val same = symbols.indices.count { it < expected.size && symbols[it] == expected[it].toInt() }
        result.put("same", 100.0 * same / expected.size).put("symbols", JSONArray(symbols.toList()))
        result.put("notNumbers", symbols.count { it < 0 })
        if (test.kind == "wav2vec2") result.put("heard", letters(symbols))
        // Before the long run, which would fill the profile.
        if (result.optString("where") == "partly") result.put("where", providers(session))
        long(session, inputs)
        result.put("memory", peakMemory())
    }

    /** Without a pause for a while: does it slow down? */
    private fun long(session: OrtSession, inputs: Map<String, OnnxTensor>) {
        val seconds = asked.getIntExtra("seconds", LONG_SECONDS)
        val power = context.getSystemService(PowerManager::class.java)
        val before = power.currentThermalStatus
        val start = SystemClock.elapsedRealtime()
        val ends = mutableListOf(0L)
        // How near the phone is to slowing down, 1 is there; asked every 10 s, as Android wants it.
        val headroom = JSONArray()
        while (ends.last() < seconds * 1000) {
            session.run(inputs).close()
            ends += SystemClock.elapsedRealtime() - start
            if (Build.VERSION.SDK_INT >= 30 && ends.last() / 10_000 >= headroom.length()) {
                headroom.put(power.getThermalHeadroom(0).toDouble().takeIf(Double::isFinite) ?: JSONObject.NULL)
            }
        }
        // Whole runs only: the one that crosses the end of the five seconds counts too, however slow the phone is.
        fun speed(runs: List<Long>) = (runs.size - 1) * KEPT_SECONDS * 1000 / (runs.last() - runs.first()).coerceAtLeast(1)
        val first = ends.indexOfFirst { it >= 5_000 }.let { if (it < 0) ends.lastIndex else it }
        val last = ends.indexOfLast { it <= ends.last() - 5_000 }.coerceAtLeast(0)
        result.put("speedAtFirst", speed(ends.subList(0, first + 1)))
        result.put("speedAtLast", speed(ends.subList(last, ends.size)))
        result.put("ends", JSONArray(ends)).put("headroom", headroom)
        result.put("heat", "$before to ${power.currentThermalStatus}")
    }

    private fun open(model: File): OrtSession {
        if (test.engine == Engine.CPU) {
            result.put("where", "CPU")
            return load("load", model) { setIntraOpNumThreads(4) }
        }
        // The chip is found by itself; the extras name another one, to try the compiler without it.
        val chip = listOf("soc_model", "htp_arch").mapNotNull { name -> asked.getStringExtra(name)?.let { name to it } }
        // The NPU looks for its part of the libraries here. What ONNX Runtime sets by itself does not work.
        val libraries = context.applicationInfo.nativeLibraryDir
        Os.setenv("ADSP_LIBRARY_PATH", libraries, true)
        fun npu(effort: String) = chip.toMap() + mapOf(
            "backend_path" to "$libraries/libQnnHtp.so",
            "htp_performance_mode" to "burst",
            "enable_htp_fp16_precision" to "1",
            // How hard the compiler tries. It may fail at one level and not at another.
            "htp_graph_finalization_optimization_mode" to effort,
        )
        val failures = JSONArray()
        for (effort in listOf("3", "1")) {
            try {
                return whole(model, npu(effort)).also { result.put("effort", effort) }
            } catch (error: Exception) {
                result.put("failures", failures.put("effort $effort: ${error.message?.take(500)}"))
            }
        }
        result.put("log", ownLog()).put("where", "partly")
        return load("load", model) { addQnn(npu("1")); profile() }
    }

    /** All of the model on the NPU, or an error. Compiling it takes long, so the result is kept in a file. */
    private fun whole(model: File, npu: Map<String, String>): OrtSession {
        val compiled = File(context.filesDir, "${test.model}.ctx.onnx")
        compiled.delete()
        load("load", model) {
            addQnn(npu)
            addConfigEntry("session.disable_cpu_ep_fallback", "1")
            addConfigEntry("ep.context_enable", "1")
            addConfigEntry("ep.context_file_path", compiled.path)
        }.close()
        result.put("where", "NPU")
        return load("loadAgain", compiled) {
            addQnn(npu)
            addConfigEntry("session.disable_cpu_ep_fallback", "1")
        }
    }

    private fun load(name: String, model: File, set: SessionOptions.() -> Unit): OrtSession {
        val start = SystemClock.elapsedRealtime()
        val session = SessionOptions().use { options -> options.set(); environment.createSession(model.path, options) }
        result.put(name, (SystemClock.elapsedRealtime() - start) / 1000.0)
        return session
    }

    private fun SessionOptions.profile() = enableProfiling(File(context.filesDir, "profile").path)

    /** The share of the time every engine took. */
    private fun providers(session: OrtSession): String {
        val file = File(session.endProfiling())
        val times = mutableMapOf<String, Double>()
        val time = Regex("\"dur\" ?: ?(\\d+)")
        val provider = Regex("\"provider\" ?: ?\"(\\w+)\"")
        file.forEachLine { line ->
            val name = provider.find(line)?.groupValues?.get(1) ?: return@forEachLine
            times.merge(name.removeSuffix("ExecutionProvider"), time.find(line)?.groupValues?.get(1)?.toDouble() ?: 0.0, Double::plus)
        }
        file.delete()
        val all = times.values.sum().coerceAtLeast(1.0)
        return times.entries.joinToString { "${it.key} ${(100 * it.value / all).toInt()}% of the time" }
    }

    private fun inputs(session: OrtSession): Map<String, OnnxTensor> {
        val sound = bytes("${test.kind}.input").asFloatBuffer()
        val shape = if (test.kind == "wav2vec2") longArrayOf(1, 112_000) else longArrayOf(1, 80, 700)
        return session.inputNames.associateWith { name ->
            if (name == "length") OnnxTensor.createTensor(environment, LongBuffer.wrap(longArrayOf(700)), longArrayOf(1))
            else OnnxTensor.createTensor(environment, sound.duplicate() as FloatBuffer, shape)
        }
    }

    /** The most probable symbol of every frame; -1 where there are no numbers. */
    private fun best(scores: OnnxTensor): IntArray {
        val (_, frames, symbols) = scores.info.shape.map { it.toInt() }
        val values = scores.floatBuffer
        return IntArray(frames) { frame ->
            var best = -1
            for (symbol in 0 until symbols) {
                val value = values[frame * symbols + symbol]
                if (!value.isNaN() && (best < 0 || value > values[frame * symbols + best])) best = symbol
            }
            best
        }
    }

    private fun letters(symbols: IntArray): String {
        val letters = "-<>?|ETAONIHSRDLUMWCFGYPBVK'XJQZ"
        val said = symbols.filterIndexed { index, symbol -> symbol > 3 && (index == 0 || symbols[index - 1] != symbol) }
        return said.map { letters[it] }.joinToString("").replace('|', ' ').trim()
    }

    private fun bytes(name: String): ByteBuffer = context.assets.open(name).use {
        val bytes = it.readBytes()
        ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).put(bytes).apply { rewind() }
    }

    private fun shorts(name: String): ShortArray = bytes(name).asShortBuffer().let { ShortArray(it.remaining()).also(it::get) }

    /** ONNX Runtime reads a file with less memory than an asset. */
    private fun unpack(name: String): File {
        val file = File(context.filesDir, name)
        if (!file.exists()) {
            val part = File(context.filesDir, "$name.part")
            context.assets.open(name).use { input -> part.outputStream().use { input.copyTo(it, 1 shl 20) } }
            part.renameTo(file)
        }
        return file
    }

    /** In MB. */
    private fun peakMemory(): Int = File("/proc/self/status").readLines().first { it.startsWith("VmHWM") }
        .filter(Char::isDigit).toInt() / 1024
}
