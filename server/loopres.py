"""A LoopRes adapter's manifest and weights, as its authors' plugin ships
them.

The model's authors publish a model's loop as a folder holding
adapter_config.json, their vLLM plugin's manifest, and adapter.safetensors,
its router's tensors, which --loop-adapter serves over a target of a family
the engine implements (the dense Qwen3.8 one): the middle layers its
manifest names run num_loops times, and at the entry of each superblock of
the second pass and at the loop's exit a router replaces the residual with a
mixture of the residuals before it (the engine's Qwen3_8 target implements
it). The loop is the manifest's and the base config's alone: its span, passes
and window, its query's rank and its heads, and the shapes of its tensors all
follow adapter_config.json over the target's config.json, nothing pinned to
one checkpoint's. The engine's descriptor reads and checks both files itself
(model/ModelDescriptor.mm, withLoopResAdapter); a start checks them here
too, before the engine starts, so an adapter this release cannot serve fails
at once, naming the file and the key, rather than as an engine refusal.
"""

import json
import struct
from math import prod
from pathlib import Path

from install.models import ModelError

# The files a LoopRes adapter's folder holds, beside one another.
MANIFEST = "adapter_config.json"
WEIGHTS = "adapter.safetensors"
FILES = (MANIFEST, WEIGHTS)

# The loop's later passes' weights: an optional manifest key naming a
# subfolder of the adapter's own, an MLX-style safetensors checkpoint of the
# loop's weight layers which the engine binds to every pass after the first
# (out/PER_PASS_WEIGHTS.md).
PASS_WEIGHTS = "loopres_pass_weights"
CHECKPOINTS = ("model.safetensors", "model.safetensors.index.json")

# The base config's file, and the section a config that holds both a text
# and a vision model keeps its text model's values under.
CONFIG = "config.json"
TEXT_CONFIG = "text_config"

# The loops this release serves: two passes, the exit router running at the
# last pass alone. The most loops an unstated max_loops names, whose keys the
# router's weights hold.
PASSES = 2
DEFAULT_MAX_LOOPS = 2 * PASSES - 1


def passes(folder):
    """How many times a token runs the middle layers, as the LoopRes
    adapter's manifest in folder names it (num_loops), None where the folder
    holds no LoopRes manifest."""
    try:
        counted = json.loads((Path(folder) / MANIFEST).read_bytes())["num_loops"]
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return counted if type(counted) is int else None


def _whole(manifest, key):
    """The whole number a manifest's key names: a value of another type, a
    bool among them, is refused naming the key."""
    value = manifest.get(key)
    if type(value) is not int:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names {key} {value!r}, "
            "which is not a whole number"
        )
    return value


def _flag(manifest, key, expected):
    """The true or false a manifest's key names, as this release serves it:
    a value of another type is refused."""
    value = manifest.get(key, expected)
    if type(value) is not bool or value != expected:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names {key} {value!r}, "
            f"which this release cannot serve: {expected!r}"
        )


def _word(manifest, key, expected, required=False):
    """The word a manifest's key names, as this release serves it: a value of
    another type or another word is refused; a key this release reads only
    where the manifest states it serves unstated."""
    value = manifest.get(key)
    if value is None and not required:
        value = expected
    if not isinstance(value, str) or value != expected:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names {key} {value!r}, "
            f"which this release cannot serve: {expected!r}"
        )


def _text_config(root):
    """The target's text config, as the base config's file holds it: a config
    of a text model alone, or the text model's own section of one that holds
    a vision model too. Its hidden size, layer count and attention period
    are the values the loop's shape derives from."""
    try:
        config = json.loads((Path(root) / CONFIG).read_bytes())
    except OSError as error:
        raise ModelError(f"cannot read the model's {CONFIG}: {error}") from None
    except ValueError as error:
        raise ModelError(f"the model's {CONFIG} is not JSON: {error}") from None
    if not isinstance(config, dict):
        raise ModelError(f"the model's {CONFIG} must be an object")
    if TEXT_CONFIG in config:
        config = config[TEXT_CONFIG]
        if not isinstance(config, dict):
            raise ModelError(f"the model's {CONFIG} names no {TEXT_CONFIG} object")
    for key in ("hidden_size", "num_hidden_layers"):
        if type(config.get(key)) is not int:
            raise ModelError(
                f"the model's {CONFIG} names {key} {config.get(key)!r}, "
                "which is not a whole number"
            )
    return config


def _attention_period(config):
    """The layers' attention period, as the base config names it: the
    full_attention_interval, or the spacing of the full-attention layers a
    layer_types list names. Whole periods of it are a loop's superblocks."""
    interval = config.get("full_attention_interval")
    if type(interval) is int:
        return interval
    layer_types = config.get("layer_types")
    if isinstance(layer_types, list) and layer_types:
        attentive = [
            index for index, kind in enumerate(layer_types) if kind == "full_attention"
        ]
        if len(attentive) > 1:
            period = attentive[1] - attentive[0]
            if period > 0 and all(
                later - earlier == period
                for earlier, later in zip(attentive, attentive[1:])
            ):
                return period
    raise ModelError(
        f"the model's {CONFIG} names no attention period a LoopRes loop "
        "takes its superblocks over"
    )


def _loop(manifest, config):
    """The loop the manifest names over the base config: its span in whole
    superblocks of the config's attention period, its two passes, its window
    of earlier passes under its max_loops, and its query's rank and heads,
    each checked as the engine's descriptor checks it, refused naming the
    manifest's key."""
    _word(manifest, "mixer_type", "loopres", required=True)
    start = _whole(manifest, "loop_start")
    end = _whole(manifest, "loop_end")
    counted = _whole(manifest, "num_loops")
    if counted != PASSES:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names num_loops {counted}, "
            f"which this release cannot serve: {PASSES}, the exit router "
            "running at the last pass alone"
        )
    maximum = manifest.get("max_loops", DEFAULT_MAX_LOOPS)
    if type(maximum) is not int or maximum < counted:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names max_loops {maximum!r}, "
            f"which is under its num_loops {counted}"
        )
    layers = config["num_hidden_layers"]
    period = _attention_period(config)
    superblocks = end - start
    if not 0 < start < end <= layers or superblocks % period:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names loop_start {start} and "
            f"loop_end {end}, a loop that does not hold whole superblocks of "
            f"the config's attention period {period} over {layers} layers"
        )
    window = manifest.get("loopres_window", 2)
    if type(window) is not int or not 0 <= window < maximum:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names loopres_window {window!r}, "
            f"which this release cannot serve: under its max_loops {maximum}"
        )
    rank = _whole(manifest, "loopres_query_rank")
    if not rank or rank % 8:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names loopres_query_rank "
            f"{rank}, which is not a whole group of the float kernels' 8"
        )
    heads = _whole(manifest, "loopres_num_heads")
    hidden = config["hidden_size"]
    if not heads or hidden % heads:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names loopres_num_heads "
            f"{heads}, which does not divide the config's hidden size {hidden}"
        )
    for key, expected in (
        ("lora_rank", 0),
        ("gate_lora_rank", 0),
        ("coda_lora_rank", 0),
    ):
        _whole_lora_rank(manifest, key, expected)
    _word(manifest, "loopres_granularity", "superblock")
    _flag(manifest, "loopres_include_prelude", True)
    _flag(manifest, "loopres_exit_attn", True)
    _flag(manifest, "per_pass_lora", False)
    _word(manifest, "state_policy", "A_FULL")
    _word(manifest, "kv_policy", "a_full")
    return {
        "superblocks": superblocks // period,
        "passes": counted,
        "max_loops": maximum,
        "rank": rank,
        "heads": heads,
        "hidden": hidden,
    }


def _whole_lora_rank(manifest, key, expected):
    value = manifest.get(key, expected)
    if type(value) is not int or value != expected:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names {key} {value!r}, "
            f"which this release cannot serve: {expected}"
        )


def _pass_weights(folder, manifest):
    """The folder the manifest's loopres_pass_weights names, checked as the
    engine's descriptor checks it: an optional subfolder of the adapter's own
    holding an MLX-style safetensors checkpoint of the loop's weight layers,
    which every pass after the first binds (out/PER_PASS_WEIGHTS.md). None
    where the manifest names none; the engine's own load checks the
    checkpoint's tensors."""
    name = manifest.get(PASS_WEIGHTS)
    if name is None:
        return None
    if not isinstance(name, str) or not name or "/" in name or ".." in name:
        raise ModelError(
            f"the LoopRes adapter's {MANIFEST} names {PASS_WEIGHTS} {name!r}, "
            "which is not a folder of its own"
        )
    directory = Path(folder) / name
    if not any((directory / checkpoint).is_file() for checkpoint in CHECKPOINTS):
        raise ModelError(
            f"the LoopRes adapter's {PASS_WEIGHTS} folder {name} holds no checkpoint"
        )
    return directory


def tensors(loop):
    """The tensors the router's safetensors holds, BF16 each, by name and
    shape: the low-rank queries (A_q, B_q) a site, its per-pass keys and
    relative biases, and its RMSNorm scales -- of the loop _loop derives, as
    the authors' router shapes them: k_loop a row for the prelude and every
    loop its max_loops keeps keys for, rel_bias a column of each, and
    w_pseudo a row a site of every pass but the first."""
    sites = loop["superblocks"] + 1
    hidden, rank, heads = loop["hidden"], loop["rank"], loop["heads"]
    keys = 1 + loop["max_loops"] * loop["superblocks"]
    return {
        **{f"loopres.A_q.{site}": (rank, hidden) for site in range(sites)},
        **{f"loopres.B_q.{site}": (hidden, rank) for site in range(sites)},
        "loopres.k_loop": (keys, hidden),
        "loopres.norm_key.weight": (hidden,),
        "loopres.norm_query.weight": (hidden,),
        "loopres.rel_bias": (sites, heads, keys),
        "loopres.w_pseudo": (max(1, loop["max_loops"] - 1), sites, hidden),
    }


def validate(folder, root):
    """The passes the LoopRes adapter in folder names, its manifest checked
    against the model's base config in root and its weights checked first:
    the values the engine implements (the loop's span in the config's
    superblocks, two passes, the window, the prelude, the exit router, the
    query's rank and heads, no LoRA, the A_FULL state policy) and every
    tensor the router reads, by name, type and shape. A manifest that asks
    for anything else, or weights the router would not read whole, is
    refused, naming the key or tensor; one that merely carries keys this
    release ignores (the authors' own carries several, inert) serves."""
    folder = Path(folder)
    try:
        manifest = json.loads((folder / MANIFEST).read_bytes())
    except OSError as error:
        raise ModelError(f"cannot read the LoopRes adapter's {MANIFEST}: {error}") from None
    except ValueError as error:
        raise ModelError(f"the LoopRes adapter's {MANIFEST} is not JSON: {error}") from None
    if not isinstance(manifest, dict):
        raise ModelError(f"the LoopRes adapter's {MANIFEST} must be an object")
    _pass_weights(folder, manifest)
    return _validate_weights(folder / WEIGHTS, _loop(manifest, _text_config(root)))


def _validate_weights(path, loop):
    """The router's tensors, by name, type and shape, from the safetensors
    header at the front of the file: its 8-byte little-endian JSON length,
    then the JSON, then the data the header's offsets name, each of which
    must lie inside the file and hold the tensor whole."""
    expected = tensors(loop)
    try:
        stored = path.stat().st_size
        with path.open("rb") as file:
            front = file.read(8)
            if len(front) < 8:
                raise ValueError("truncated header length")
            size = struct.unpack("<Q", front)[0]
            if size > 1 << 24:
                raise ValueError("header too large")
            header = json.loads(file.read(size))
    except OSError as error:
        raise ModelError(f"cannot read the LoopRes adapter's {WEIGHTS}: {error}") from None
    except ValueError as error:
        raise ModelError(f"the LoopRes adapter's {WEIGHTS} is unreadable: {error}") from None
    if not isinstance(header, dict):
        raise ModelError(f"the LoopRes adapter's {WEIGHTS} holds no tensor header")
    found = {name: info for name, info in header.items() if name != "__metadata__"}
    for name, shape in expected.items():
        if name not in found:
            raise ModelError(f"the LoopRes adapter's {WEIGHTS} holds no {name}")
        info = found[name]
        if not isinstance(info, dict):
            raise ModelError(f"the LoopRes adapter's {WEIGHTS} holds no {name} header")
        if info.get("shape") != list(shape):
            raise ModelError(
                f"the LoopRes adapter's {WEIGHTS} holds {name} "
                f"{info.get('shape')}, not {list(shape)}"
            )
        if info.get("dtype") != "BF16":
            raise ModelError(f"the LoopRes adapter's {WEIGHTS} holds a {name} that is not BF16")
        offsets = info.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(offset) is not int for offset in offsets)
        ):
            raise ModelError(f"the LoopRes adapter's {WEIGHTS} names {name} no data range")
        start, end = offsets
        if not 0 <= start <= end or end - start != prod(shape) * 2:
            raise ModelError(f"the LoopRes adapter's {WEIGHTS} holds no whole {name}")
        if 8 + size + end > stored:
            raise ModelError(f"the LoopRes adapter's {WEIGHTS} is truncated before {name}")
    for name in found:
        if name not in expected:
            raise ModelError(f"the LoopRes adapter's {WEIGHTS} holds a tensor this release does not read: {name}")
    return loop["passes"]
