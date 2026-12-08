import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOL = Path(__file__).with_name("m3tis_bundle.py")


def write_safetensors(path: Path, tensors: dict):
    header, blobs, offset = {}, [], 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def write_pack_v3(path: Path, layers: int, experts: int, comps: list, magic: bytes = b"M3TISPK3"):
    """comps: per expert in key order, three (bytes, k2) pairs."""
    toc_off, toc_bytes = 4096, layers * experts * 64
    cursor = (toc_off + toc_bytes + 4095) // 4096 * 4096
    toc, data = bytearray(toc_bytes), bytearray()
    for key, parts in enumerate(comps):
        rec = toc[key * 64 : (key + 1) * 64]
        for p, (blob, k2) in enumerate(parts):
            aligned = (len(blob) + 4095) // 4096 * 4096
            struct.pack_into("<Q", rec, p * 8, cursor + len(data))
            struct.pack_into("<I", rec, 24 + p * 4, len(blob))
            struct.pack_into("<I", rec, 36 + p * 4, aligned)
            rec[52 + p] = k2
            data += blob + bytes(aligned - len(blob))
        toc[key * 64 : (key + 1) * 64] = rec
    hdr = bytearray(4096)
    struct.pack_into("<8sIIQQ", hdr, 0, magic, layers, experts, toc_off, toc_bytes)
    pad = cursor - toc_off - toc_bytes
    path.write_bytes(bytes(hdr) + bytes(toc) + bytes(pad) + bytes(data))


def trellis(k2: int, fill: int) -> bytes:
    # A [1, 1, k2 * 8] I16 trellis: k2 * 16 bytes.
    return bytes([fill]) * (k2 * 16)


def run(*args):
    return subprocess.run([sys.executable, "-I", str(TOOL), *map(str, args)], capture_output=True, text=True)


class Bundle(unittest.TestCase):
    def checkpoint(self, root: Path, model_type: str, prefix: str, k2: int, extra=None) -> Path:
        ckpt = root / "ckpt"
        ckpt.mkdir()
        cfg = {"model_type": model_type, "text_config": {"num_hidden_layers": 1}}
        (ckpt / "config.json").write_text(json.dumps(cfg))
        tensors = {"model.language_model.norm.weight": ("BF16", [2], b"\0" * 4)}
        for proj, fill in zip(("gate", "up", "down"), (1, 2, 3)):
            name = f"{prefix}layers.0.mlp.experts.0.{proj}_proj"
            tensors[f"{name}.trellis"] = ("I16", [1, 1, k2 * 8], trellis(k2, fill))
            tensors[f"{name}.suh"] = ("F16", [2], b"\0" * 4)
        tensors.update(extra or {})
        write_safetensors(ckpt / "model-00001-of-00001.safetensors", tensors)
        return ckpt

    def test_glm_mixed_width_pack_still_bundles(self):
        # README GLM flow: a 3-bit checkpoint (k2=6) with a 3b-hot/2b-cold pack, so cold experts
        # are k2=4 in the pack. The pack check must not apply.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = self.checkpoint(root, "glm_moe_dsa", "model.language_model.", 6)
            pack = root / "glm_v2_3b2b.m3tis"
            write_pack_v3(pack, 1, 1, [[(trellis(4, f), 4) for f in (1, 2, 3)]])
            result = run(ckpt, pack, root / "out")
            self.assertEqual(result.returncode, 0, result.stderr)
            meta = json.loads((root / "out" / "model.safetensors.index.json").read_text())["metadata"]
            self.assertEqual(set(meta), {"total_size", "m3tis_pack_file", "m3tis_pack_bytes"})

    def qwen4(self, root: Path, pack_parts) -> subprocess.CompletedProcess:
        ckpt = self.checkpoint(root, "qwen4_exp", "model.language_model.", 6)
        (ckpt / "ngram_embedding.safetensors").write_bytes(b"")
        pack = root / "experts.m3tis"
        write_pack_v3(pack, 1, 1, [pack_parts])
        return run(ckpt, pack, root / "out")

    def test_qwen4_records_pack_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = self.qwen4(root, [(trellis(6, f), 6) for f in (1, 2, 3)])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("byte for byte", result.stdout)
            meta = json.loads((root / "out" / "model.safetensors.index.json").read_text())["metadata"]
            self.assertEqual(meta["m3tis_pack_k2"], [6, 6, 6])
            self.assertEqual(len(meta["m3tis_pack_sample_sha256"]), 64)

    def test_qwen4_rejects_wrong_width_and_same_width_wrong_bytes(self):
        for parts, message in [
            ([(trellis(6, 1), 6), (trellis(5, 2), 5), (trellis(6, 3), 6)], "projection 1 has k2=5"),
            ([(trellis(6, 1), 6), (trellis(6, 9), 6), (trellis(6, 3), 6)], "projection 1 bytes differ"),
        ]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                result = self.qwen4(root, parts)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertFalse((root / "out").exists())

    def ernie55_checkpoint(self, root: Path):
        ckpt = root / "ernie_ckpt"
        ckpt.mkdir()
        cfg = {
            "model_type": "ernie5_5_moe",
            "num_hidden_layers": 2,
            "first_k_dense_replace": 1,
        }
        (ckpt / "config.json").write_text(json.dumps(cfg))
        (ckpt / "encoding_ernie.py").write_text("# encoding\n")
        (ckpt / "flashindexer").mkdir()
        write_safetensors(ckpt / "flashindexer" / "flashindexer.safetensors", {"idx.gate": ("BF16", [2], b"\x01" * 4)})
        tensors = {
            "model.embed_tokens.weight": ("BF16", [2, 2], b"\0" * 8),
            "model.layers.0.mlp.gate_proj.weight": ("F8_E4M3", [2, 2], b"\0" * 4),
            "model.mtp.feature_projection.weight": ("F8_E4M3", [2, 2], b"\0" * 4),
        }
        pack_experts = []
        for layer_prefix, base in (("model.layers.1", 10), ("model.mtp.0", 20)):
            parts = []
            for p_idx, proj in enumerate(("w1", "w3", "w2")):
                w = bytes([base + p_idx]) * 32  # [2, 16] I8
                s = bytes([127 + p_idx]) * 2    # [2, 1] F8_E8M0
                p = f"{layer_prefix}.block_sparse_moe.experts.0.{proj}"
                tensors[f"{p}.weight"] = ("I8", [2, 16], w)
                tensors[f"{p}.weight_scale_inv"] = ("F8_E8M0", [2, 1], s)
                parts.append((w + s, 8))
            pack_experts.append(parts)
        write_safetensors(ckpt / "model-00001-of-00001.safetensors", tensors)
        return ckpt, pack_experts

    def test_ernie55_bundles_mxfp4_and_preserves_dense_and_flashindexer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, pack_experts = self.ernie55_checkpoint(root)
            pack = root / "experts.m3tis"
            write_pack_v3(pack, 2, 1, pack_experts, magic=b"M3TISPK4")
            result = run(ckpt, pack, root / "out")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("byte for byte", result.stdout)
            out = root / "out"
            idx = json.loads((out / "model.safetensors.index.json").read_text())
            self.assertEqual(
                set(idx["weight_map"]),
                {
                    "model.embed_tokens.weight",
                    "model.layers.0.mlp.gate_proj.weight",
                    "model.mtp.feature_projection.weight",
                },
            )
            self.assertEqual(idx["metadata"]["m3tis_pack_layers"], 2)
            self.assertEqual(idx["metadata"]["m3tis_pack_experts"], 1)
            self.assertEqual(idx["metadata"]["m3tis_pack_k2"], [8] * 6)
            self.assertTrue((out / "flashindexer" / "flashindexer.safetensors").is_file())
            self.assertTrue((out / "encoding_ernie.py").is_file())
            self.assertTrue((out / "experts.m3tis").is_file())

    def test_ernie55_rejects_wrong_magic_or_corrupted_scale_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt, pack_experts = self.ernie55_checkpoint(root)
            bad_magic = root / "wrong_magic.m3tis"
            write_pack_v3(bad_magic, 2, 1, pack_experts, magic=b"M3TISPK3")
            res = run(ckpt, bad_magic, root / "out1")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("requires M3TISPK4", res.stderr)
            self.assertFalse((root / "out1").exists())

            bad_bytes = [list(pack_experts[0]), list(pack_experts[1])]
            blob, k2 = bad_bytes[1][2]
            bad_bytes[1][2] = (blob[:-1] + bytes([blob[-1] ^ 1]), k2)
            bad_pack = root / "bad_bytes.m3tis"
            write_pack_v3(bad_pack, 2, 1, bad_bytes, magic=b"M3TISPK4")
            res = run(ckpt, bad_pack, root / "out2")
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("bytes differ", res.stderr)
            self.assertFalse((root / "out2").exists())


if __name__ == "__main__":
    unittest.main()
