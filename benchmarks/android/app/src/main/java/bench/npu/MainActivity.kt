package bench.npu

import android.app.Activity
import android.app.ActivityManager
import android.content.ClipData
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.Process
import android.util.Log
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.content.FileProvider
import java.io.File
import java.time.Instant
import org.json.JSONObject

private const val TIME_LIMIT = 6 * 60 * 1000L

class MainActivity : Activity() {
    private val main = Handler(Looper.getMainLooper())
    private lateinit var output: TextView
    private lateinit var start: Button
    private lateinit var share: Button
    private val finished = StringBuilder()
    private val data = JSONObject()
    private var connection: ServiceConnection? = null
    private val here by lazy { testsHere(intent.getBooleanExtra("all", false)) }

    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        output = TextView(this).apply {
            typeface = Typeface.MONOSPACE
            textSize = 12f
            setTextIsSelectable(true)
        }
        start = Button(this).apply { text = "Start (about ${here.size + 2} minutes)"; setOnClickListener { begin() } }
        share = Button(this).apply { text = "Share results"; visibility = View.GONE; setOnClickListener { share() } }
        val column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val edge = (16 * resources.displayMetrics.density).toInt()
            setPadding(edge, edge, edge, edge)
            addView(start)
            addView(share)
            addView(ScrollView(this@MainActivity).apply { addView(output) })
        }
        setContentView(FrameLayout(this).apply { fitsSystemWindows = true; addView(column) })
        output.text = "$device\n\nClose other apps, keep this one open, and unplug the charger if you can."
        if (intent.getBooleanExtra("run", false)) begin()
    }

    override fun onDestroy() {
        connection?.let(::unbindService)
        super.onDestroy()
    }

    private val device: String
        get() {
            val chip = if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else Build.HARDWARE
            val snapdragon = if (isSnapdragon) "" else "\nNot a Snapdragon: this app cannot use its NPU, only the CPU."
            return "${Build.MANUFACTURER} ${Build.MODEL}, chip $chip, Android ${Build.VERSION.RELEASE}$snapdragon"
        }

    private fun begin() {
        start.isEnabled = false
        share.visibility = View.GONE
        finished.clear().append(device).append("\n")
        val memory = ActivityManager.MemoryInfo().also { getSystemService(ActivityManager::class.java).getMemoryInfo(it) }
        data.put("format", 1).put("app", packageManager.getPackageInfo(packageName, 0).versionName)
            .put("started", Instant.now().toString()).put("maker", Build.MANUFACTURER).put("model", Build.MODEL)
            .put("chip", if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else Build.HARDWARE)
            .put("android", Build.VERSION.RELEASE).put("patch", Build.VERSION.SECURITY_PATCH)
            .put("cores", Runtime.getRuntime().availableProcessors()).put("memory", memory.totalMem / 1_000_000)
            .put("tests", JSONObject())
        next(here)
    }

    private fun next(rest: List<Test>) {
        val test = rest.firstOrNull()
        if (test == null) {
            output.text = "$finished\nDone. Please share the results."
            Log.i("NpuBench", finished.toString())
            start.isEnabled = true
            share.visibility = View.VISIBLE
            return
        }
        output.text = "$finished\n${test.title}: running, up to 2 minutes…"
        val (json, marker) = File(filesDir, "${test.id}.json") to File(filesDir, "${test.id}.started")
        json.delete()
        marker.delete()
        var over = false
        fun finish(crash: String) {
            if (over) return
            over = true
            main.removeCallbacksAndMessages(null)
            connection?.let(::unbindService)
            connection = null
            val result = if (json.exists()) JSONObject(json.readText()) else JSONObject().put("error", crash)
                .put("log", marker.takeIf { it.exists() }?.readText()?.toIntOrNull()?.let { ownLog(it) }.orEmpty())
            // The next test of the same model unpacks it again: all of them take more than a gigabyte.
            if (rest.drop(1).none { it.model == test.model }) {
                filesDir.listFiles()?.filter { it.name.startsWith(test.model) }?.forEach(File::delete)
            }
            finished.append("\n").append(describe(test, result))
            data.getJSONObject("tests").put(test.id, result)
            main.postDelayed({ next(rest.drop(1)) }, 3000)
        }
        connection = object : ServiceConnection {
            override fun onServiceConnected(name: ComponentName, binder: IBinder) = Unit
            override fun onServiceDisconnected(name: ComponentName) = finish("the process crashed")
        }
        bindService(Intent(this, Worker::class.java).putExtras(intent).putExtra("test", test.id), connection!!, Context.BIND_AUTO_CREATE)
        main.postDelayed({
            marker.takeIf { it.exists() }?.readText()?.toIntOrNull()?.let(Process::killProcess)
            finish("stopped after ${TIME_LIMIT / 60_000} minutes")
        }, TIME_LIMIT)
    }

    private fun describe(test: Test, result: JSONObject): String = buildString {
        fun number(name: String, digits: Int = 0) = "%.${digits}f".format(java.util.Locale.ROOT, result.optDouble(name))
        append("== ${test.title}\n")
        val where = result.optString("where")
        if (test.engine == Engine.SNAPDRAGON_NPU && "NPU" !in where && "QNN" !in where) append("THE NPU WAS NOT USED\n")
        if (result.has("ms")) {
            append("speed      ${number("speed")}x (${number("ms", 1)} ms, 90%: ${number("ms90", 1)} ms)\n")
            append("45 s long  ${number("speedAtFirst")}x at first, ${number("speedAtLast")}x at last, heat ${result.optString("heat")}\n")
            append("same as computer ${number("same", 1)}%\n")
            append("load       ${number("load", 1)} s")
            if (result.has("loadAgain")) append(", again ${number("loadAgain", 1)} s")
            append("\nmemory     ${result.optInt("memory")} MB\nran on     ${result.optString("where")}\n")
            if (result.has("heard")) append("heard      ${result.optString("heard")}\n")
        }
        for (name in listOf("error", "firstTry", "notAll", "log")) {
            if (result.optString(name).isNotBlank()) append("$name: ${result.optString(name)}\n")
        }
    }

    /** The page as text, and a file with every single measurement. */
    private fun share() {
        val folder = File(cacheDir, "results").apply { mkdirs() }
        val file = File(folder, "speech-align-${Build.MODEL.replace(Regex("\\W+"), "-")}.json")
        file.writeText(data.toString(1))
        val uri = FileProvider.getUriForFile(this, "$packageName.results", file)
        val send = Intent(Intent.ACTION_SEND).setType("application/json").putExtra(Intent.EXTRA_STREAM, uri)
            .putExtra(Intent.EXTRA_TEXT, finished.toString()).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        send.clipData = ClipData.newRawUri("results", uri)
        startActivity(Intent.createChooser(send, null))
    }
}
