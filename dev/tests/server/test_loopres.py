import json
import struct
import tempfile
import unittest
from pathlib import Path

from install.models import ModelError
from server import loopres, serve_options

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SABI = FIXTURES / "loopres-adapter"
QWEN4 = FIXTURES / "loop-adapter"

# The base config the Sabi target ships, as its assembled root holds it: a
# text model of the family's hidden size, layers and attention period.
SABI_CONFIG = {"hidden_size": 5120, "num_hidden_layers": 64, "full_attention_interval": 4}
SABI_MANIFEST = json.loads((SABI / loopres.MANIFEST).read_text())

# The router's tensors, every one BF16 of the shape it reads.
GOOD = {name: ("BF16", shape) for name, shape in loopres.tensors(
    loopres._loop(SABI_MANIFEST, SABI_CONFIG)).items()}


def write_safetensors(path, tensors):
    """A safetensors file holding tensors, name -> (dtype, shape): its header
    then each tensor's zeroed data, at the offsets the header names."""
    header, start, data = {}, 0, b""
    for name, (dtype, shape) in tensors.items():
        size = 2 if dtype == "BF16" else 4
        bytes_ = size
        for extent in shape:
            bytes_ *= extent
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, start + bytes_]}
        start += bytes_
        data += bytes(bytes_)
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)


class LoopResAdapterTest(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.directory) / "model"
        self.root.mkdir()
        (self.root / loopres.CONFIG).write_text(json.dumps(SABI_CONFIG))
        self.folder = Path(self.directory) / "loopres-adapter"
        self.folder.mkdir()
        (self.folder / loopres.MANIFEST).write_text((SABI / loopres.MANIFEST).read_text())
        self.weights = self.folder / loopres.WEIGHTS

    def adapter(self, manifest=None, tensors=None):
        """The adapter folder as its manifest and weights name them, with a
        test's replacements."""
        if manifest is not None:
            (self.folder / loopres.MANIFEST).write_text(json.dumps(manifest))
        write_safetensors(self.weights, tensors or GOOD)
        return self.folder

    def test_the_released_adapter_validates(self):
        """Sabi-Noema-1.5's manifest, as its authors release it, serves: it
        names the loop this release runs, and its inert keys (its LoRA ranks
        of zero, its state policy, its anchor and cache settings) do not
        refuse it."""
        folder = self.adapter()
        self.assertEqual(loopres.passes(folder), 2)
        self.assertEqual(loopres.validate(folder, self.root), 2)

    def test_a_manifest_without_its_inert_keys_serves_too(self):
        """Only the values the engine implements are read: a manifest that
        leaves the authors' inert keys out serves the same loop."""
        manifest = json.loads((SABI / loopres.MANIFEST).read_text())
        for key in (
            "state_policy",
            "kv_policy",
            "loopres_seq_prior",
            "use_parcae_anchor",
            "anchor_init",
            "pass_gate_init",
            "mixer_bottleneck",
            "lpt_local_window",
            "index_cache_k",
            "index_cache_sink",
            "index_cache_local",
            "xkv_rank",
            "lora_alpha",
            "lora_dropout",
            "lora_targets",
            "attn_implementation",
            "unfreeze_core",
            "unfreeze_coda",
            "coda_lora_alpha",
        ):
            manifest.pop(key, None)
        self.assertEqual(loopres.validate(self.adapter(manifest=manifest), self.root), 2)

    def test_a_manifest_of_another_loop_s_shape_serves(self):
        """The loop is the manifest's and the base config's alone: a manifest
        of another span, rank, window and max_loops, over a config of another
        hidden size, layer count and attention period, serves with the
        tensors its shape reads -- nothing of one checkpoint's is pinned."""
        config = {"hidden_size": 4096, "num_hidden_layers": 32, "full_attention_interval": 2}
        (self.root / loopres.CONFIG).write_text(json.dumps(config))
        manifest = {
            "mixer_type": "loopres",
            "loop_start": 4,
            "loop_end": 16,
            "num_loops": 2,
            "max_loops": 3,
            "loopres_window": 1,
            "loopres_query_rank": 32,
            "loopres_num_heads": 8,
            "loopres_granularity": "superblock",
            "loopres_include_prelude": True,
            "loopres_exit_attn": True,
        }
        # Six superblocks, seven sites, keys for three loops: 1 + 3 * 6 rows.
        shapes = loopres.tensors(loopres._loop(manifest, config))
        self.assertEqual(shapes["loopres.k_loop"], (19, 4096))
        self.assertEqual(shapes["loopres.rel_bias"], (7, 8, 19))
        self.assertEqual(shapes["loopres.w_pseudo"], (2, 7, 4096))
        tensors = {name: ("BF16", shape) for name, shape in shapes.items()}
        self.assertEqual(loopres.validate(self.adapter(manifest=manifest, tensors=tensors), self.root), 2)

    def test_a_manifest_that_asks_for_anything_else_is_refused(self):
        """Each value the engine implements is required: a manifest naming
        another mixer, loop, span, granularity, window, prelude, exit, query
        rank, heads or LoRA, or another state policy, is refused naming the
        key."""
        for key, value in (
            ("mixer_type", "lora"),
            ("loop_start", 15),
            ("loop_end", 46),
            ("num_loops", 3),
            ("loopres_granularity", "block"),
            ("loopres_window", 3),
            ("loopres_include_prelude", False),
            ("loopres_exit_attn", False),
            ("loopres_query_rank", 7),
            ("loopres_num_heads", 7),
            ("lora_rank", 8),
            ("gate_lora_rank", 4),
            ("coda_lora_rank", 4),
            ("per_pass_lora", True),
            ("state_policy", "a_split"),
            ("max_loops", 1),
        ):
            with self.subTest(key=key):
                manifest = json.loads((SABI / loopres.MANIFEST).read_text())
                manifest[key] = value
                folder = self.adapter(manifest=manifest)
                with self.assertRaises(ModelError) as caught:
                    loopres.validate(folder, self.root)
                self.assertIn(key, str(caught.exception))

    def test_a_manifest_of_a_shape_its_weights_do_not_hold_is_refused(self):
        """The manifest's shape and its weights' must agree: a rank or heads
        the manifest names that its tensors do not hold is refused naming the
        tensor, as the engine's own load refuses it."""
        for key, value, tensor in (
            ("loopres_query_rank", 64, "loopres.A_q.0"),
            ("loopres_num_heads", 4, "loopres.rel_bias"),
        ):
            with self.subTest(key=key):
                manifest = json.loads((SABI / loopres.MANIFEST).read_text())
                manifest[key] = value
                folder = self.adapter(manifest=manifest)
                with self.assertRaises(ModelError) as caught:
                    loopres.validate(folder, self.root)
                self.assertIn(tensor, str(caught.exception))

    def test_a_base_config_without_an_attention_period_is_refused(self):
        """The loop's superblocks are the base config's attention period: a
        config that names neither a full_attention_interval nor the spacing
        of full-attention layers, or one whose layers space them unevenly,
        cannot serve a loop."""
        for config in (
            {"hidden_size": 5120, "num_hidden_layers": 64},
            {"hidden_size": 5120, "num_hidden_layers": 64, "layer_types": ["full_attention"]},
            {
                "hidden_size": 5120,
                "num_hidden_layers": 6,
                "layer_types": ["full_attention", "gdn", "gdn", "full_attention", "gdn", "full_attention"],
            },
        ):
            with self.subTest(config=config):
                (self.root / loopres.CONFIG).write_text(json.dumps(config))
                with self.assertRaises(ModelError) as caught:
                    loopres.validate(self.adapter(), self.root)
                self.assertIn("attention period", str(caught.exception))

    def test_a_base_config_of_layer_types_serves(self):
        """A config that names no full_attention_interval serves by the
        spacing of the full-attention layers its layer_types name, as the
        engine's descriptor reads it."""
        config = {
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "layer_types": ["gdn", "gdn", "gdn", "full_attention"] * 16,
        }
        (self.root / loopres.CONFIG).write_text(json.dumps(config))
        self.assertEqual(loopres.validate(self.adapter(), self.root), 2)

    def test_weights_the_router_would_not_read_whole_are_refused(self):
        """The router reads each of its named tensors, BF16 of an exact
        shape: one the folder leaves out, shapes another way, holds in
        another type, or holds beside them a tensor it does not read, is
        refused naming the tensor."""
        for name, tensors, mentioned in (
            ("missing", {k: v for k, v in GOOD.items() if k != "loopres.k_loop"}, "loopres.k_loop"),
            ("shape", {**GOOD, "loopres.k_loop": ("BF16", (25, 2560))}, "loopres.k_loop"),
            ("dtype", {**GOOD, "loopres.w_pseudo": ("F32", (2, 9, 5120))}, "loopres.w_pseudo"),
            ("extra", {**GOOD, "loopres.other": ("BF16", (4,))}, "loopres.other"),
        ):
            with self.subTest(name=name):
                folder = self.adapter(tensors=tensors)
                with self.assertRaises(ModelError) as caught:
                    loopres.validate(folder, self.root)
                self.assertIn(mentioned, str(caught.exception))

    def test_weights_that_are_not_safetensors_are_refused(self):
        """The weights are read from the safetensors header at the front of
        the file: a file without one, or a header that is not JSON, is
        refused, as a folder without the manifest is no adapter at all."""
        self.weights.write_bytes(b"not a safetensors file")
        with self.assertRaises(ModelError):
            loopres.validate(self.folder, self.root)
        self.weights.write_bytes(struct.pack("<Q", 1 << 40))
        with self.assertRaises(ModelError):
            loopres.validate(self.folder, self.root)
        (self.folder / loopres.MANIFEST).unlink()
        with self.assertRaises(ModelError):
            loopres.validate(self.folder, self.root)

    def test_a_manifest_of_the_wrong_types_is_refused(self):
        """Every checked value is read whole: a manifest that names a string
        or a null where a number belongs, a number where a flag belongs, a
        float where a whole number belongs, or no num_loops at all (a PEFT
        LoRA's config, say), is refused naming the key, not a crash."""
        manifest = json.loads((SABI / loopres.MANIFEST).read_text())
        without = {key: value for key, value in manifest.items() if key != "num_loops"}
        for key, value in (
            ("num_loops", "2"),
            ("num_loops", None),
            ("num_loops", 2.0),
            ("num_loops", True),
            ("loopres_window", "2"),
            ("loopres_window", None),
            ("loopres_window", True),
            ("loopres_window", -1),
            ("max_loops", "3"),
            ("max_loops", None),
            ("lora_rank", False),
            ("per_pass_lora", 1),
            ("loopres_include_prelude", 1),
            ("loopres_granularity", 5),
            ("state_policy", 5),
            ("mixer_type", 5),
        ):
            with self.subTest(key=key, value=value):
                changed = dict(manifest)
                changed[key] = value
                with self.assertRaises(ModelError) as caught:
                    loopres.validate(self.adapter(manifest=changed), self.root)
                self.assertIn(key, str(caught.exception))
        # A manifest that names no num_loops at all, a PEFT LoRA's config
        # for one, is refused naming the key.
        with self.assertRaises(ModelError) as caught:
            loopres.validate(self.adapter(manifest=without), self.root)
        self.assertIn("num_loops", str(caught.exception))
        # A window of 0 is a window this release serves.
        changed = dict(manifest)
        changed["loopres_window"] = 0
        self.assertEqual(loopres.validate(self.adapter(manifest=changed), self.root), 2)

    def test_weights_whose_header_lies_are_refused(self):
        """The weights' header is read as tensors: a header that is not an
        object, a tensor's entry that is not one, or offsets that do not
        hold the tensor whole inside the file, are refused, not crashed on
        or accepted."""
        # A file the weights hold whole.
        whole = self.folder / "whole.safetensors"
        write_safetensors(whole, GOOD)
        good = whole.read_bytes()
        size = struct.unpack("<Q", good[:8])[0]
        tensors = json.loads(good[8 : 8 + size])
        whole.unlink()
        # A header that is not an object.
        text = b"[]"
        self.weights.write_bytes(struct.pack("<Q", len(text)) + text)
        with self.assertRaises(ModelError) as caught:
            loopres.validate(self.folder, self.root)
        self.assertIn("tensor header", str(caught.exception))
        # A tensor's entry that is not an object.
        text = json.dumps({"loopres.k_loop": 5}).encode()
        self.weights.write_bytes(struct.pack("<Q", len(text)) + text)
        with self.assertRaises(ModelError):
            loopres.validate(self.folder, self.root)
        # Offsets that lie: none at all, a range past the file, a range that
        # does not hold the tensor whole.
        for offsets in (None, [0, 1 << 40], [0, 1]):
            changed = {name: dict(info) for name, info in tensors.items()}
            changed["loopres.k_loop"]["data_offsets"] = offsets
            text = json.dumps(changed).encode()
            self.weights.write_bytes(struct.pack("<Q", len(text)) + text + b"\x00" * 8)
            with self.assertRaises(ModelError):
                loopres.validate(self.folder, self.root)
        # A file the header's last offset runs past.
        self.weights.write_bytes(good[: len(good) // 2])
        with self.assertRaises(ModelError) as caught:
            loopres.validate(self.folder, self.root)
        self.assertIn("truncated", str(caught.exception))

    def test_the_loopres_pass_weights_folder_is_checked(self):
        """The loop's later passes' weights (out/PER_PASS_WEIGHTS.md): an
        optional loopres_pass_weights key naming a subfolder of the adapter's
        own holding an MLX-style checkpoint of the loop's layers. A manifest
        without the key serves as before; one whose folder holds a checkpoint
        serves; one naming a folder without one, a path that leaves the
        adapter's, or a value of another type, is refused naming the key."""
        manifest = json.loads((SABI / loopres.MANIFEST).read_text())
        self.assertEqual(loopres.validate(self.adapter(manifest=manifest), self.root), 2)
        manifest[loopres.PASS_WEIGHTS] = "pass-weights"
        with self.assertRaises(ModelError) as caught:
            loopres.validate(self.adapter(manifest=manifest), self.root)
        self.assertIn("no checkpoint", str(caught.exception))
        pass_folder = self.folder / "pass-weights"
        pass_folder.mkdir()
        (pass_folder / "model.safetensors").write_bytes(b"")
        self.assertEqual(loopres.validate(self.adapter(manifest=manifest), self.root), 2)
        for value in ("../elsewhere", "nested/folder", 3, True, ""):
            with self.subTest(value=value):
                manifest[loopres.PASS_WEIGHTS] = value
                with self.assertRaises(ModelError) as caught:
                    loopres.validate(self.adapter(manifest=manifest), self.root)
                self.assertIn(loopres.PASS_WEIGHTS, str(caught.exception))

    def test_a_folder_without_the_manifest_names_no_passes(self):
        """A Qwen4 loop adapter's folder, or any other, is no LoopRes
        adapter: it names no passes, and --loop-adapter serves it as the kind
        its manifest names (server.server._loop_passes)."""
        self.assertIsNone(loopres.passes(QWEN4))
        self.assertIsNone(loopres.passes(QWEN4.parent))
        self.assertEqual(serve_options.LOOPRES_ADAPTER_FILES, loopres.FILES)


if __name__ == "__main__":
    unittest.main()
