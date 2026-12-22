"""Small CPU PyTorch oracle using the release Transformer, with CPU equivalents for TileLang ops."""
import json
import struct
import sys
import types
from pathlib import Path

import torch as t
import torch.nn.functional as F

root, dest = map(Path, sys.argv[1:3])
mode = sys.argv[3]
draft = mode in ("vl", "draft_exl")
vl = mode == "vl"
exl = mode in ("exl","draft_exl")
flash = mode == "flash"
v41 = draft or mode in ("mx4", "exl")
activation_block = 128 if flash else 32
sys.path.insert(0, str(root / ("v41" if v41 else "v4flash") / "inference"))
t.set_num_threads(1)
t.manual_seed(267 if mode == "real_vision" else int(sys.argv[4]))
t.set_grad_enabled(False)
t.set_default_dtype(t.bfloat16)
def real_vision():
    from PIL import Image
    from safetensors import safe_open
    import vision
    import image_processor as ip
    from io import BytesIO
    ckpt = Path(sys.argv[4])
    cfg = json.loads((ckpt/"config.json").read_text())
    vc = cfg["vision_config"]
    args = types.SimpleNamespace(vision_dim=vc["hidden_size"], vision_n_heads=vc["num_attention_heads"],
        vision_n_layers=vc["num_hidden_layers"], vision_inter_dim=vc["intermediate_size"],
        vision_patch_size=vc["patch_size"], vision_rope_theta=vc["rope_theta"],
        vision_downsample_ratio=vc["downsample_ratio"], dim=cfg["text_config"]["hidden_size"],
        vision_max_wh_ratio=vc["max_wh_ratio"], vision_min_pixels=vc["min_pixels"],
        vision_max_n_token=vc["max_image_tokens"])
    index = json.loads((ckpt/"model.safetensors.index.json").read_text())["weight_map"]
    def weight(k):
        with safe_open(ckpt/index[k],framework="pt",device="cpu") as f:
            return f.get_tensor(k)
    with t.device("meta"):
        vit, aligner = vision.ViT(args), vision.Aligner(args)
    for name, module in [("vision",vit), ("aligner",aligner)]:
        module.load_state_dict({k:weight(name+"."+k) for k in module.state_dict()},assign=True)
    image = Image.frombytes("RGB", (560, 546), bytes((j*17+j//73)%256 for j in range(560*546*3)))
    data = BytesIO()
    image.save(data,format="PNG")
    patches,nh,nw,lh,lw = ip.load_image({"data":data.getvalue()},args)
    features = aligner(vit(patches,nh,nw),nh,nw)
    kinds = ip.image_token_types(lh,lw)
    out = t.empty(len(kinds),args.dim)
    out[kinds==ip.IMAGE] = features
    for tag,name in [(ip.IMAGE_START,"image_start"),(ip.IMAGE_END,"image_end"),(ip.IMAGE_NEW_LINE,"image_newline")]:
        out[kinds==tag] = weight(name)
    dest.write_bytes(out.float().numpy().tobytes())


if mode == "real_vision":
    sys.path.insert(0,str(root/"v41"/"inference"))
    real_vision()
    sys.exit(0)

fp8 = t.float8_e4m3fn
fp4 = t.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=t.float32)


def quant(x, block, *args, scale_dtype=None, four=False, **kwargs):
    a = x.float().unflatten(-1, (-1, block))
    peak = a.abs().amax(-1, keepdim=True)
    if four and scale_dtype == fp8:
        scale = (peak.clamp_min(6 / 512) / 6).to(fp8).float()
    else:
        scale = (peak.clamp_min(1e-30 if four else .0001) / (6 if four else 448)).log2().ceil().exp2()
    q = a / scale
    if four:
        # Ties go to the code with an even low bit.
        cuts = (fp4[:-1] + fp4[1:]) * .5
        mag = q.abs().unsqueeze(-1)
        code = ((mag > cuts) | ((mag == cuts) & (t.arange(7) % 2 == 1))).sum(-1)
        q = fp4[code].copysign(q)
    else:
        q = q.to(fp8).float()
    return x.copy_((q * scale).flatten(-2))


def sparse(q, kv, sink, ids, scale):
    vals = kv[0, ids.long().clamp_min(0)].double()
    scores = t.einsum("bshd,bskd->bshk", q.double(), vals) * scale
    scores.masked_fill_(ids.unsqueeze(2) < 0, -t.inf)
    sinks = sink.double().view(1, 1, -1, 1).expand(*scores.shape[:-1], 1)
    probs = t.cat([scores, sinks], -1).softmax(-1)[..., :-1]
    return t.einsum("bshk,bskd->bshd", probs, vals).to(q.dtype).contiguous()


def sinkhorn(m, scale, base, hc, iters, eps):
    a, b, z = (m * t.repeat_interleave(scale, t.tensor([4, 4, 16])) + base).split([4, 4, 16], -1)
    z = z.unflatten(-1, (4, 4)).softmax(-1) + eps
    for i in range(iters):
        if i:
            z /= z.sum(-1, keepdim=True) + eps
        z /= z.sum(-2, keepdim=True) + eps
    return a.sigmoid() + eps, b.sigmoid() * 2, z


had = t.ones(1, 1, dtype=t.float64)
for _ in range(7):
    had = t.kron(had, t.tensor([[1., 1.], [1., -1.]], dtype=t.float64))
had /= 128 ** .5


def rotate(x):
    return (x.double().unflatten(-1, (-1, 128)) @ had).flatten(-2)


sys.modules["kernel"] = types.SimpleNamespace(
    act_quant=quant, fp4_act_quant=lambda *a, **kw: quant(*a, **kw, four=True),
    hc_split_sinkhorn=sinkhorn, sparse_attn=sparse, fp4_gemm=None, fp8_gemm=None)
if v41:
    # Some staged specs omit the separate Engram module.
    if not (root / "v41/inference/engram.py").exists():
        sys.path.insert(1, "/mnt/models/m3tis/DeepSeek-V4.1-Flash-1214/inference")
    import image_processor as ip
import model

model.rotate_activation = lambda x: rotate(x).to(x.dtype)
ratios = [0, 0, 2, 2, 1, 1] if v41 else [0, 4, 128]
vocab = 128
h = 128
experts = 3
eng = dict(engram_layer_ids=[1], engram_num_embeddings=[64], engram_max_ngram_size=3,
           engram_vocab_size=17, engram_n_heads=1, engram_head_dim=256, engram_compressed_vocab_size=vocab)
if v41:
    import engram
    engram.build_compressed_token_map = lambda _: (list(range(vocab)), vocab)
    extra = dict(kv_source_layers=[2, 4], index_source_layers=[2, 4, 5], candidate_source_layer=4,
                 candidate_topk_blocks=2, candidate_block_size=8, **eng)
else:
    extra = dict(n_hash_layers=1)
if draft:
    extra.update(dspark_block_size=5, dspark_noise_token_id=125, dspark_target_layer_ids=(1,4,5),
                 dspark_markov_rank=64, dspark_n_routed_experts=4, dspark_n_activated_experts=3, temperature=0.)
if vl:
    extra.update(vision_n_layers=2, vision_dim=64, vision_n_heads=2, vision_inter_dim=96, vision_patch_size=4,
                 vision_downsample_ratio=3, vision_max_n_token=64, vision_min_pixels=0, image_token_id=126)
args = model.ModelArgs(max_seq_len=144, max_batch_size=1, dtype="bf16", expert_dtype=None, vocab_size=vocab,
                       dim=h, moe_inter_dim=h, n_layers=len(ratios), n_mtp_layers=3 if draft else 0, n_heads=2,
                       n_routed_experts=experts, n_activated_experts=2, route_scale=1.5, swiglu_limit=10.,
                       q_lora_rank=h, o_groups=2, o_lora_rank=h, head_dim=512, rope_head_dim=64,
                       window_size=8, compress_ratios=ratios+([0]*3 if draft else []), index_n_heads=32, index_head_dim=128,
                       index_topk=6, compress_rope_theta=160000., rope_factor=1., **extra)
net = model.Transformer(args, None) if v41 else model.Transformer(args)
cfg = dict(hidden_size=h, vocab_size=vocab, moe_intermediate_size=h, num_hidden_layers=len(ratios),
           n_routed_experts=experts, num_experts_per_tok=2, num_attention_heads=2, n_shared_experts=1,
           q_lora_rank=h, o_groups=2, o_lora_rank=h, num_key_value_heads=1, head_dim=512,
           qk_rope_head_dim=64, sliding_window=8, compress_ratios=ratios, index_n_heads=32,
           index_head_dim=128, index_topk=6, hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6,
           rms_norm_eps=args.norm_eps, scoring_func="sqrtsoftplus", routed_scaling_factor=1.5,
           swiglu_limit=10., max_position_embeddings=144, rope_theta=10000, compress_rope_theta=160000)
if v41:
    cfg.update(kv_source_layer_ids=[2, 4], index_source_layer_ids=[2, 4, 5], candidate_source_layer_id=4,
               candidate_topk_blocks=2, candidate_block_size=8, engram_pad_token_id=2, **eng)
    cfg = dict(model_type="deepseek_v41", text_config=cfg, quantization_config=(
        dict(quant_method="exl3", codebook="mul1") if exl else dict(quant_method="fp8", weight_block_size=[32, 32])))
else:
    cfg.update(model_type="deepseek_v4", num_hash_layers=1,
               quantization_config=(dict(quant_method="fp8", weight_block_size=[128,128]) if flash else
                                    dict(quant_method="modelopt", quant_algo="MXFP8")))
if draft:
    cfg["text_config"].update(num_nextn_predict_layers=3, dspark_block_size=5, dspark_noise_token_id=125,
        dspark_target_layer_ids=[1,4,5], dspark_markov_rank=64, dspark_n_routed_experts=4, dspark_num_experts_per_tok=3)
if vl:
    cfg.update(image_token_id=126, vision_config=dict(model_type="deepseek_v41_vision", num_hidden_layers=2,
        hidden_size=64,num_attention_heads=2,intermediate_size=96,patch_size=4,downsample_ratio=3,
        max_image_tokens=64,min_pixels=0,rope_theta=10000))
dest.mkdir(exist_ok=True)
(dest / "config.json").write_text(json.dumps(cfg))
(dest / "dsv41_token_map.json").write_text(json.dumps(list(range(vocab))))
tensors = {}
tags = {t.int8:"I8", t.uint8:"U8", t.int16:"I16", t.int32:"I32", t.int64:"I64", t.float16:"F16",
        t.bfloat16:"BF16", t.float32:"F32", fp8:"F8_E4M3", t.float8_e8m0fnu:"F8_E8M0"}


def raw(x):
    return x.contiguous().reshape(-1).view(t.uint8).numpy().tobytes()


def save(path, entries):
    body, header = bytearray(), {}
    for name, x in entries.items():
        begin = len(body)
        body.extend(raw(x))
        header[name] = dict(dtype=tags[x.dtype], shape=list(x.shape), data_offsets=[begin, len(body)])
    data = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(data)) + data + body)


codebooks = {}
exl_weights = {}


def mul1(name, n, k, bits):
    # Independent FP64 reconstruction from procedural codebook and WH rotations.
    tr = t.randint(-32768, 32768, (k//16, n//16, 16*bits), dtype=t.int16)
    a = t.ones(k, dtype=t.float16)
    b = t.full((n,), .06 if name == "head" else .025, dtype=t.float16)
    tensors.update({name+".trellis":tr, name+".mul1":t.tensor(0, dtype=t.int32), name+".suh":a, name+".svh":b})
    words = tr.view(t.int32).long() & 0xffffffff
    pairs = (words << 32) | words.roll(-1, -1)
    p = t.arange(256)
    start = ((p + 1)*bits-16) % (256*bits)
    state = (pairs[..., start//32] >> (48-start%32)) & 65535
    product = state * 0x83dcd12d
    total = sum((product >> shift) & 255 for shift in range(0, 32, 8))
    const = t.tensor([0x1eee, 0xc931], dtype=t.uint16).view(t.float16).float()
    vals = ((1024+total).float()*const[0]+const[1]).half().double()
    lane, j = p//8, p%8
    tile = t.empty_like(vals)
    tile[..., (2*(lane%4)+j%2+8*(j//2%2))*16 + lane//4+8*(j//4)] = vals
    w = tile.unflatten(-1,(16,16)).transpose(1,2).reshape(k,n)
    codebooks[name] = w, a, b


def mul1_linear(x, name):
    w, suh, svh = codebooks[name]
    # EXL3 stores the rotated input in FP16 before accumulating the dot products.
    xh = rotate(x.double() * suh).half().double()
    return (rotate(xh @ w) * svh).to(x.dtype)


def install_mul1():
    # Keep the upstream module graph. Substitute only calls on the compressed
    # parameters, including the grouped projection and the FP32 LM head.
    linear, einsum = F.linear, t.einsum

    def project(x, weight, bias=None):
        name = exl_weights.get(weight.data_ptr())
        if name is None:
            return linear(x, weight, bias)
        assert bias is None
        return mul1_linear(x, name)

    def grouped(equation, *args):
        if equation == "bsgd,grd->bsgr":
            x, weight = args
            name = exl_weights[weight.data_ptr()]
            return t.stack([mul1_linear(x[:,:,g], name+f".slice.{g}") for g in range(x.size(2))], 2)
        return einsum(equation, *args)

    F.linear, t.einsum = project, grouped


def make_weight(name, w):
    n, k = w.shape
    routed = ".ffn.experts." in name
    if exl:
        if name.endswith(".wo_a"):
            for g in range(2):
                mul1(name+f".slice.{g}", n//2, k, 5)
        else:
            bits = (3 + name.endswith("w2")) if routed else (6 if name == "head" else 5)
            mul1(name, n, k, bits)
        exl_weights[w.data_ptr()] = name
        return
    vals = t.zeros(n,k,dtype=t.float32)
    vals[t.arange(n),t.randint(k,(n,))] = t.randint(0,2,(n,)).float()*2-1
    if routed and (v41 or flash):
        codes = (vals.abs()*2 + (vals<0)*8).byte()
        tensors[name+".weight"] = (codes[:,::2] | (codes[:,1::2]<<4)).view(t.int8)
    else:
        tensors[name+".weight"] = vals.to(fp8)
    scale = .25 if routed or "shared_experts" in name else .5
    bn, bk = (128,128) if flash and not routed else ((32,32) if v41 and not routed else (1,32))
    scales = t.full(((n+bn-1)//bn,k//bk),scale,dtype=t.float32)
    if not (flash and not routed and name.endswith(".wq_a")):
        scales = scales.to(t.float8_e8m0fnu)
    tensors[name+(".weight_scale" if mode=="mx8" else ".scale")] = scales.view(t.uint8) if mode=="mx8" else scales
    return vals*scale


for key, p in net.named_parameters():
    base = key.removesuffix(".weight")
    if ".engram.embed." in key:
        if key.endswith("weight"):
            p.copy_(t.randint(-4,5,p.shape).float().to(fp8))
        else:
            p.copy_(t.full(p.shape,.125,dtype=t.float32).to(t.float8_e8m0fnu))
    elif key.endswith("tid2eid"):
        p.copy_(t.stack([t.arange(vocab)%3,(t.arange(vocab)+1)%3],-1))
    elif key.endswith("gate.bias"):
        p.copy_(t.tensor([.5, .1, 2., -.4][:p.numel()]))
    elif key.endswith("gate.bias_vl"):
        p.copy_(t.tensor([1., 2., -2., .4][:p.numel()]))
    elif key.startswith(("vision.", "aligner.")):
        if "norm" in key:
            p.fill_(1.)
        else:
            p.copy_(t.randn(p.shape,dtype=t.float32)*.06)
    elif "norm." in key or key.endswith((".q_weight",".k_weight")):
        p.fill_(1.)
    elif key.endswith("_scale"):
        p.fill_(.3)
    elif key == "embed.weight":
        p.copy_(t.randn(p.shape,dtype=t.float32)*.6)
    elif key.endswith(".weight") and (
        (key == "head.weight" and exl) or
        (key.startswith(("layers.", "mtp.")) and ".markov_head." not in key and ".confidence_head." not in key
         and not key.endswith((".gate.weight","weights_proj.weight","indexer.wk.weight"))
         and not (".compressor." in key and not exl)
         and not (".indexer." in key and not v41)
         and not (key.endswith("wo_a.weight") and not v41)
         and not (".engram." in key and exl))):
        w = make_weight(base, p)
        if not exl:
            p.copy_(w)
            if not key.endswith("wo_a.weight"):
                mod = net.get_submodule(base)
                mod.register_forward_pre_hook(lambda module, xs: (quant(xs[0].clone(),activation_block),))
        continue
    else:
        p.copy_((t.randn(p.shape,dtype=t.float32)*(.06 if key=="head.weight" else .02)).bfloat16())
    if exl and ".markov_head." in key:
        key = key.replace(".embed.", ".markov_w1.").replace(".head.", ".markov_w2.")
        if ".markov_w2." in key:
            tensors[key] = p.half()
            continue
    tensors[key] = p.long() if key.endswith("tid2eid") else p.detach()

external = {k:v for k,v in tensors.items() if exl and ".engram.embed." in k}
if external:
    (dest/"external").mkdir(exist_ok=True)
    save(dest/"external/engram.safetensors", external)
save(dest/"model.safetensors", {k:v for k,v in tensors.items() if k not in external})
# Independent indexed pack writer. The Rust CLI writer is exercised by its own round-trip tests.
def write_pack(prefix, layers, experts, path):
    pack, toc, strides = bytearray(4096), bytearray(), [0]*3
    for l in range(layers):
        for e in range(experts):
            record = bytearray(64)
            for i, w in enumerate([1,3,2]):
                name = f"{prefix}.{l}.ffn.experts.{e}.w{w}"
                if exl:
                    data = raw(tensors[name+".trellis"])
                    width = tensors[name+".trellis"].shape[2]//16
                else:
                    data = raw(tensors[name+".weight"]) + raw(tensors[name+(".weight_scale" if mode=="mx8" else ".scale")])
                    width = 16 if mode=="mx8" else 8
                padded = (len(data)+4095)//4096*4096
                struct.pack_into("<Q",record,8*i,len(pack))
                struct.pack_into("<I",record,24+4*i,len(data))
                struct.pack_into("<I",record,36+4*i,padded)
                record[52+i]=width
                strides[i]=max(strides[i],padded)
                pack.extend(data.ljust(padded,b"\0"))
            struct.pack_into("<I",record,48,l*experts+e)
            toc.extend(record)
    magic = b"M3TISPK2" if exl else (b"M3TISPK5" if mode=="mx8" else b"M3TISPK4")
    struct.pack_into("<8sIIQQQQQ",pack,0,magic,layers,experts,len(pack),len(toc),*strides)
    (dest/path).write_bytes(pack+toc)

write_pack("layers",len(ratios),experts,"experts.m3tis")
if draft:
    write_pack("mtp",3,4,"dspark_experts.m3tis")
if exl:
    install_mul1()
if mode=="mx4":
    for layer in net.layers:
        layer.ffn.gate.bias[2]=-t.inf
tokens = (t.arange(25 if v41 else 131)*29+7)%vocab
if vl:
    from PIL import Image
    from io import BytesIO
    data = BytesIO()
    Image.frombytes("RGB",(28,20),bytes((j*13+j//37)%256 for j in range(28*20*3))).save(data,format="PNG")
    patches,nh,nw,lh,lw = ip.load_image({"data":data.getvalue()},args)
    kinds = ip.image_token_types(lh,lw)
    types = t.full_like(tokens, ip.TEXT)
    types[3:3+len(kinds)] = kinds
    tokens[types>=0] = 126
    img = ip.ImageInput(3,patches,nh,nw,kinds)
    span = t.empty(1,len(kinds)+3,h)
    net.merge_image_embeddings([[img]],span)
    (dest/"image.bin").write_bytes(raw(span[:,3:]))
    out = net(tokens[None,:],images=[[img]],token_types=types[None,:])
else:
    out = net(tokens[None,:])
if draft:
    anchor, _, taps = out
    net.forward_spec(anchor,taps[:,:-1],0)
    ids, proposed, confidence = net.forward_spec(anchor,taps[:,-1:],taps.shape[1]-1)
    (dest/"draft.bin").write_bytes(raw(proposed.float()))
    (dest/"draft_ids.bin").write_bytes(raw(ids.int()))
    (dest/"confidence.bin").write_bytes(raw(confidence.sigmoid().float()))
logits = out[1] if v41 else out
assert logits.isfinite().all() and logits.abs().max() > .01
(dest/"reference.bin").write_bytes(raw(logits.float()))
