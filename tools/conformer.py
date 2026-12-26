"""Parts of the scripts that make models: the Conformer with an input of one size and numbers that fit 16 bits, as the
NPU of a phone and the Neural Engine want it."""
import wave
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

SAMPLES = 112_000  # 7 s, of which the library keeps 5 s
COLUMNS = SAMPLES // 160


def example():
    """The first 7 s of examples/recording.wav."""
    with wave.open(str(Path(__file__).parent.parent / "examples/recording.wav")) as file:
        return np.frombuffer(file.readframes(SAMPLES), "<i2").astype(np.float32) / 32768


def features(sound, bands=80):
    """The log mel spectrum of NVIDIA NeMo."""
    step = np.log(6.4) / 27
    hertz = lambda mel: np.where(mel < 15, mel * 200 / 3, 1000 * np.exp((mel - 15) * step))
    edges = hertz(np.linspace(0, 15 + np.log(8) / step, bands + 2))
    rise = edges[:, None] - np.linspace(0, 8000, 257)
    width = np.diff(edges)
    bank = np.maximum(0, np.minimum(-rise[:-2] / width[:-1, None], rise[2:] / width[1:, None]))
    bank *= (2 / (edges[2:] - edges[:-2]))[:, None]
    window = np.zeros(512)
    window[56:456] = np.hanning(400)
    sound = sound * 0.1 / np.sqrt((sound**2).mean())
    sound = np.pad(np.concatenate([sound[:1], sound[1:] - 0.97 * sound[:-1]]), 256)
    pieces = np.lib.stride_tricks.sliding_window_view(sound, 512)[::160] * window
    result = np.log((np.abs(np.fft.rfft(pieces)) ** 2) @ bank.T + 2**-24)[:COLUMNS]
    return ((result - result.mean(0)) / (result.std(0, ddof=1) + 1e-5)).T.astype(np.float32)


def simplify(source, target, sizes={}):
    """Fixed sizes, and everything computed that follows from them. Only standard operations are left."""
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(target)
    for name, size in sizes.items():
        options.add_free_dimension_override_by_name(name, size)
    ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
    # ONNX Runtime will optimize the file again and make the same names: give these others.
    model = onnx.load(target)
    names = {tensor.name: f"w{index}" for index, tensor in enumerate(model.graph.initializer)}
    for tensor in model.graph.initializer:
        tensor.name = names[tensor.name]
    for node in model.graph.node:
        node.input[:] = [names.get(name, name) for name in node.input]
    del model.graph.value_info[:]
    used = {node.domain for node in model.graph.node}
    kept = [domain for domain in model.opset_import if domain.domain in used]
    del model.opset_import[:]
    model.opset_import.extend(kept)
    onnx.save(model, target)


def one_step_norms(path, inputs):
    """Puts one operation for the eight that make up every layer norm of the Conformer. An NPU counts with 16 bits, which
    end at 65504, and the squares inside reach 460 million. The norm does not change when its input is scaled, so large
    inputs are made small first.

    Epsilon is not scaled along, as it should be to the letter: 1e-5 / 512² is zero in 16 bits, and then nothing guards
    the division. It changes the norms by 0.005 % at most, measured with speech, noise and silence."""
    model = onnx.load(path)
    graph = model.graph
    maker = {name: node for node in graph.node for name in node.output}
    users = {}
    for node in graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node)
    squares = [node for node in graph.node if node.op_type == "Pow"]
    centred = [square.input[0] for square in squares]
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    probe.graph.output.extend(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None) for name in centred)
    session = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
    largest = [float(np.abs(value).max()) for value in session.run(centred, inputs)]
    scaled = 0
    for square, large in zip(squares, largest):
        minus = maker[square.input[0]]
        (mean,) = users[square.output[0]]
        (plus,) = users[mean.output[0]]
        (root,) = users[plus.output[0]]
        (divide,) = users[root.output[0]]
        (weight,) = users[divide.output[0]]
        (bias,) = users[weight.output[0]]
        assert [node.op_type for node in (minus, mean, plus, root, divide, weight, bias)] == [
            "Sub", "ReduceMean", "Add", "Sqrt", "Div", "Mul", "Add"]
        source = minus.input[0]
        constant = lambda node, other: next(name for name in node.input if name != other)
        new = []
        if large > 100:
            scale = f"scale{scaled}"
            graph.initializer.append(onnx.numpy_helper.from_array(np.float32(2.0 ** -np.ceil(np.log2(large / 50))), scale))
            new.append(onnx.helper.make_node("Mul", [source, scale], [scale + "d"]))
            source, scaled = scale + "d", scaled + 1
        new.append(onnx.helper.make_node("LayerNormalization", [
            source, constant(weight, divide.output[0]), constant(bias, weight.output[0])], bias.output, axis=-1, epsilon=1e-5))
        place = list(graph.node).index(bias)
        for node in reversed(new):
            graph.node.insert(place, node)
        for node in (maker[minus.input[1]], minus, square, mean, plus, root, divide, weight, bias):
            graph.node.remove(node)
    model.opset_import[0].version = 17
    onnx.checker.check_model(model)
    onnx.save(model, path)
    print(len(squares), "norms,", scaled, "of them scaled")


def fixed_conformer(source, target):
    """Makes the model from `model.onnx` of csukuangfj/sherpa-onnx-nemo-ctc-en-conformer-small."""
    session = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
    sizes = {name: size for value in session.get_inputs() for name, size in zip(value.shape, (1, 80, COLUMNS))
             if isinstance(name, str)}
    simplify(source, target, sizes)
    one_step_norms(target, {"audio_signal": features(example())[None], "length": np.array([COLUMNS])})
