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


def write_pack_v3(path: Path, layers: int, experts: int, comps: list):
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
    struct.pack_into("<8sIIQQ", hdr, 0, b"M3TISPK3", layers, experts, toc_off, toc_bytes)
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


if __name__ == "__main__":
    unittest.main()
