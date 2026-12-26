package bench.npu

import android.app.Activity
import android.app.ActivityManager
import android.content.ClipData
import android.content.ClipboardManager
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
import android.widget.Toast
import androidx.core.content.FileProvider
import java.io.File
import java.io.IOException
import java.time.Instant
import org.json.JSONObject

private const val TIME_LIMIT = 8 * 60 * 1000L

class MainActivity : Activity() {
    private val main = Handler(Looper.getMainLooper())
    private lateinit var output: TextView
    private lateinit var start: Button
    private lateinit var buttons: LinearLayout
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
        start = Button(this).apply { text = "Start (about ${here.size + 1} minutes)"; setOnClickListener { begin() } }
        buttons = LinearLayout(this).apply {
            visibility = View.GONE
            for ((title, action) in listOf("Share" to ::share, "Save file" to ::save, "Copy text" to ::copy)) {
                val button = Button(context).apply { text = title; setOnClickListener { action() } }
                addView(button, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            }
        }
        val column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val edge = (16 * resources.displayMetrics.density).toInt()
            setPadding(edge, edge, edge, edge)
            addView(start)
            addView(buttons)
            addView(ScrollView(this@MainActivity).apply { addView(output) })
        }
        setContentView(FrameLayout(this).apply { fitsSystemWindows = true; addView(column) })
        output.text = "$device\n\nClose other apps, keep this one open, and unplug the charger if you can."
        if (intent.getBooleanExtra("run", false) && state == null) begin() else restore()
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
        results.delete()
        data.remove("text")
        // Models a run left behind that did not finish, perhaps of an older version of the app.
        filesDir.listFiles()?.filter { ".onnx" in it.name }?.forEach(File::delete)
        buttons.visibility = View.GONE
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
            buttons.visibility = View.VISIBLE
            data.put("text", finished.toString())
            store()?.let { output.append("\n\nThe results are not stored: $it. Use Copy text, or make room and use Save file.") }
            return
        }
        output.text = "$finished\n${test.title}: running, up to 8 minutes…"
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
            val written = runCatching { JSONObject(json.readText()) }.getOrNull()
            val result = written ?: JSONObject().put("error", crash)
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
            override fun onServiceDisconnected(name: ComponentName) = finish("the test crashed, or there is no room for its files")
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
            append("long run   ${number("speedAtFirst")}x at first, ${number("speedAtLast")}x at last, heat ${result.optString("heat")}\n")
            append("same as computer ${number("same", 1)}%\n")
            append("load       ${number("load", 1)} s")
            if (result.has("loadAgain")) append(", again ${number("loadAgain", 1)} s")
            append("\nmemory     ${result.optInt("memory")} MB\nran on     ${result.optString("where")}\n")
            if (result.optInt("notNumbers") > 0) append("NOT NUMBERS in ${result.optInt("notNumbers")} frames\n")
            if (result.has("heard")) append("heard      ${result.optString("heard")}\n")
        }
        for (name in listOf("error", "failures", "log")) {
            if (result.optString(name).isNotBlank()) append("$name: ${result.optString(name)}\n")
        }
    }

    /** The results of the last whole run. Android may end the app while another one is on the screen. */
    private val results get() = File(File(filesDir, "results"), fileName)

    /** Why it did not work, if so. */
    private fun store(): String? = runCatching {
        results.parentFile?.mkdirs()
        val part = File(results.path + ".part")
        part.writeText(data.toString(1))
        if (!part.renameTo(results)) throw IOException("the file cannot be renamed")
    }.exceptionOrNull()?.message

    private fun restore() {
        val text = runCatching { JSONObject(results.readText()).getString("text") }.getOrNull() ?: return
        finished.clear().append(text)
        output.text = "$finished\nThese are the results of the last run."
        buttons.visibility = View.VISIBLE
    }

    private val fileName get() = "speech-align-${Build.MODEL.replace(Regex("\\W+"), "-")}.json"

    /** A file with every single measurement. */
    private fun share() {
        if (!results.exists() && store() != null) {
            Toast.makeText(this, "There is no room for the file. Use Copy text.", Toast.LENGTH_LONG).show()
            return
        }
        val uri = FileProvider.getUriForFile(this, "$packageName.results", results)
        // As a file of no special kind: some phones offer hardly any app for JSON.
        val send = Intent(Intent.ACTION_SEND).setType("*/*").putExtra(Intent.EXTRA_STREAM, uri)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        send.clipData = ClipData.newRawUri("results", uri)
        startActivity(Intent.createChooser(send, null))
    }

    /** The same file, in a folder of the owner's choice. */
    private fun save() {
        val create = Intent(Intent.ACTION_CREATE_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
            .setType("application/json").putExtra(Intent.EXTRA_TITLE, fileName)
        startActivityForResult(create, 1)
    }

    @Deprecated("The replacement needs another library")
    override fun onActivityResult(request: Int, answer: Int, intent: Intent?) {
        val uri = intent?.data?.takeIf { answer == RESULT_OK } ?: return
        val saved = runCatching {
            if (!results.exists() && !data.has("text")) throw IOException("the results are gone")
            val stream = contentResolver.openOutputStream(uri, "wt") ?: throw IOException("the folder cannot be written to")
            stream.use { it.write(if (results.exists()) results.readBytes() else data.toString(1).toByteArray()) }
        }
        val message = saved.fold({ "Saved" }, { "Not saved: ${it.message}. Try another folder, or Share." })
        Toast.makeText(this, message, Toast.LENGTH_LONG).show()
    }

    /** What is on the screen. */
    private fun copy() {
        getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("NPU bench", finished))
        Toast.makeText(this, "Copied", Toast.LENGTH_SHORT).show()
    }
}
