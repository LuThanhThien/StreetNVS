"""Run the released 81-frame StreetNVS model in stages on a small BF16 GPU."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
import mmap
import os
from pathlib import Path
import time

from accelerate import init_empty_weights
from diffsynth.models.wan_video_text_encoder import HuggingfaceTokenizer, WanTextEncoder
from diffsynth.models.wan_video_vae import WanVideoVAE38, WanVideoVAEStateDictConverter
from peft import LoraConfig, inject_adapter_in_model
from PIL import Image
from safetensors import safe_open
import torch

from experiments.resolution import HEIGHT as H, WIDTH as W, HIGH_RES, SIZE
from experiments.block_reader import BlockReader
from experiments.vae_memory import bound_workspace, decode_frames
from streetnvs.data import load_sample
from streetnvs.model import StreetNVSModel
from streetnvs.pipeline import StreetNVSPipeline, model_fn_wan_video
from streetnvs.pipeline_units import (
    StreetNVSUnit_CameraControl,
    StreetNVSUnit_ImageEmbedderFused,
    StreetNVSUnit_ReferenceLatents,
)

from experiments.paper_batch import SCENE, WORK
N = 81
DTYPE = torch.bfloat16
CAPTION = "The video depicts a view of a street"


def save(value, path):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def mapped(path):
    with torch.serialization.set_default_mmap_options(mmap.MAP_SHARED):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def vae(weights, encoding):
    with init_empty_weights():
        v = WanVideoVAE38()
    state = WanVideoVAEStateDictConverter().from_civitai(
        mapped(weights / "Wan2.2_VAE.pth")
    )
    v.load_state_dict(state, assign=True, strict=True)
    components = (
        (v.model.encoder, v.model.conv1)
        if encoding
        else (v.model.conv2, v.model.decoder)
    )
    bound_workspace(v, rows=16 if encoding else 4, min_width=24 if HIGH_RES and not encoding else 100)
    for layer in components:
        layer.to(device="cuda", dtype=DTYPE)
    return v.eval()


def text(weights):
    tokenizer = HuggingfaceTokenizer(
        str(weights / "google/umt5-xxl"), seq_len=512, clean="whitespace"
    )
    with torch.device("meta"):
        model = WanTextEncoder().eval()
    model.load_state_dict(
        mapped(weights / "models_t5_umt5-xxl-enc-bf16.pth"), assign=True
    )
    encoded = []
    for prompt in (CAPTION, ""):
        ids, mask = tokenizer(prompt, return_mask=True, add_special_tokens=True)
        encoded.append(
            (model.token_embedding(ids).to(device="cuda", dtype=DTYPE), mask.cuda())
        )
    for block in model.blocks:
        block.to(device="cuda", dtype=DTYPE)
        encoded = [(block(x, mask), mask) for x, mask in encoded]
        block.to_empty(device="meta")
    norm = model.norm.to(device="cuda", dtype=DTYPE)
    output = []
    for x, mask in encoded:
        x = norm(x)
        x[:, int(mask.sum()) :] = 0
        output.append(x.cpu())
    save(output, WORK / "text.pt")


def condition(pipe, weights, data, camera, start, anchor, state):
    sample, row = load_sample(
        data, str(SCENE), camera, start, refs=list("01234"), num_frames=N, height=H, width=W
    )
    assert row["prompt"] == CAPTION
    if anchor:
        with Image.open(anchor) as im:
            sample["input_image"] = im.convert("RGB")
    numbers = {
        k: sample[k]
        for k in (
            "camera_w2cs",
            "camera_Ks",
            "camref_images_w2cs",
            "camref_images_Ks",
            "camref_temporal_ids",
        )
    }
    pipe.vae = vae(weights, True)
    options = dict(
        height=H, width=W, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)
    )
    noise = pipe.generate_noise((1, 48, 21, H // 16, W // 16), seed=42, rand_device="cuda")
    print("Encoding initial view and five references", flush=True)
    fused = StreetNVSUnit_ImageEmbedderFused().process(
        pipe, sample.pop("input_image"), noise, **options
    )
    refs = StreetNVSUnit_ReferenceLatents().process(
        pipe, sample.pop("camref_images"), fused["latents"], **options
    )
    # Same RGB/mask/depth encodes and padding as StreetNVSUnit_COND, one input on GPU at a time.
    padding = pipe.vae.encode(
        torch.full((1, 3, 1, H, W), -1.0, dtype=DTYPE, device="cuda"), device="cuda"
    )
    pad = padding.expand(-1, -1, 5, -1, -1)
    streams = []
    for key, prefix in (
        ("cond_video", refs["camref_latents"]),
        ("cond_video_mask", pad),
        ("cond_depth_video", pad),
    ):
        print(f"Encoding {key}", flush=True)
        v = pipe.preprocess_video(sample.pop(key))
        z = pipe.vae.encode(v, device="cuda", tiled=False)
        streams.append(torch.cat((prefix, z), dim=2).cpu())
        del v, z
    save(
        dict(
            latents=refs["latents"].cpu(),
            first=fused["first_frame_latents"].cpu(),
            refs=refs["camref_latents"].cpu(),
            cond_context=torch.cat(streams, dim=1),
            camera=numbers,
        ),
        state / "condition.pt",
    )


def chunked_feed_forward(forward, features):
    # The MLP acts independently on each token. Attention still sees the entire clip.
    output = torch.empty_like(features)
    for start in range(0, features.shape[1], 1024):
        tokens = slice(start, start + 1024)
        output[:, tokens] = forward(features[:, tokens])
    return output


def load_dit(path, stack):
    with init_empty_weights():
        model = StreetNVSModel(H, W)
        model = inject_adapter_in_model(
            LoraConfig(r=1024, lora_alpha=1024, target_modules=["ffn.0", "ffn.2"]),
            model,
        )
    ck = stack.enter_context(
        safe_open(str(path), framework="pt", device="cpu", backend="pread")
    )
    assert ck.metadata().get("streetnvs_format") == "2" and set(ck.keys()) == set(
        model.state_dict()
    )
    reader = BlockReader(stack.enter_context(path.open("rb", buffering=0)))
    for name, part in model.named_children():
        if name == "geo_dit_blocks":
            for i, b in enumerate(part):
                reader.attach(b, i)
                if HIGH_RES:
                    b.ffn.forward = partial(chunked_feed_forward, b.ffn.forward)
        else:
            part.load_state_dict(
                {k: ck.get_tensor(name + "." + k) for k in part.state_dict()},
                assign=True,
                strict=True,
            )
            part.to(device="cuda", dtype=DTYPE)
    return model.eval()


def denoise(pipe, weights, checkpoint, state):
    cached = torch.load(state / "condition.pt", weights_only=True, map_location="cpu")
    pos, neg = [t.cuda() for t in torch.load(WORK / "text.pt", weights_only=True)]
    pipe.scheduler.set_timesteps(20, denoising_strength=1.0, shift=5.0)
    with ExitStack() as stack:
        pipe.geo_dit = load_dit(checkpoint, stack)
        d = StreetNVSUnit_CameraControl().process(
            pipe, height=H, width=W, num_frames=N, **cached["camera"]
        )
        args = dict(
            **d,
            camref_temporal_ids=cached["camera"]["camref_temporal_ids"],
            cond_context=cached["cond_context"].cuda(),
        )
        z = cached["latents"].cuda()
        completed = 0
        if (state / "step.pt").exists():
            last = torch.load(state / "step.pt", weights_only=True)
            completed, z = last["step"], last["z"].cuda()
        paired = os.getenv("STREETNVS_PAIRED_CFG", "1") == "1"
        check_pair = paired
        for i, t in enumerate(pipe.scheduler.timesteps):
            if i < completed:
                continue
            before = time.monotonic()
            ts = t[None].to(device="cuda", dtype=DTYPE)
            if paired:
                try:
                    a, b = model_fn_wan_video(
                        pipe.geo_dit, z, ts, pos, negative_context=neg, **args
                    )
                except torch.cuda.OutOfMemoryError:
                    paired = False
                    print("Using sequential guidance to fit available VRAM", flush=True)
            if check_pair and paired:
                expected_a, expected_b = a.cpu(), b.cpu()
                del a, b
            if not paired or check_pair:
                if check_pair:
                    torch.cuda.empty_cache()
                original_a = model_fn_wan_video(pipe.geo_dit, z, ts, pos, **args)
                original_b = model_fn_wan_video(pipe.geo_dit, z, ts, neg, **args)
                if paired:
                    paired = torch.equal(expected_a, original_a.cpu()) and torch.equal(expected_b, original_b.cpu())
                    print(f"Paired guidance matches sequential tensors: {paired}", flush=True)
                a, b = original_a, original_b
                check_pair = False
            z = pipe.scheduler.step(b + 5.0 * (a - b), t, z)
            z[:, :, :5] = cached["refs"]
            z[:, :, 5:6] = cached["first"]
            assert torch.isfinite(z).all()
            save(dict(step=i + 1, z=z.cpu()), state / "step.pt")
            print(
                f"Step {i+1}/20: {time.monotonic()-before:.1f} s, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB",
                flush=True,
            )
        save(z[:, :, 5:].cpu(), state / "sample.pt")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("text", "condition", "denoise", "decode"))
    p.add_argument("camera", choices=("lane", "bev", "orbit", "shallow", "low_drone"))
    p.add_argument("start", type=int)
    p.add_argument("--anchor", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.91)
    torch.manual_seed(42)
    weights = Path(os.getenv("STREETNVS_BASE", "models/Wan2.2-TI2V-5B"))
    checkpoint = Path(
        os.getenv("STREETNVS_DIT", "models/StreetNVS/streetnvs.safetensors")
    )
    data = WORK / f"{args.camera}-{args.start:03d}"
    state = WORK / f"state-{args.camera}-{args.start:03d}"
    if HIGH_RES:
        if args.camera != "low_drone":
            raise ValueError("Experiment 06 uses the shallow drone path")
        state = WORK / f"state-low_drone-{SIZE}-{args.start:03d}"
    state.mkdir(parents=True, exist_ok=True)
    pipe = StreetNVSPipeline(device="cuda", torch_dtype=DTYPE)
    then = time.monotonic()
    if args.stage == "text":
        text(weights)
    elif args.stage == "condition":
        condition(pipe, weights, data, args.camera, args.start, args.anchor, state)
    elif args.stage == "denoise":
        denoise(pipe, weights, checkpoint, state)
    else:
        pipe.vae = vae(weights, False)
        z = torch.load(state / "sample.pt", weights_only=True)
        if HIGH_RES:
            pixels = pipe.vae.decode(
                z, device="cuda", tiled=True, tile_size=(16, 24), tile_stride=(12, 18)
            )
            frames = pipe.vae_output_to_video(pixels)
        else:
            frames = decode_frames(pipe, z)
        from experiments.outputs import publish_window

        publish_window(args.camera, args.start, frames)
    elapsed = time.monotonic() - then
    (state / f"{args.stage}-timing.json").write_text(
        json.dumps(
            dict(
                seconds=elapsed,
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                cuda=torch.version.cuda,
            )
        )
    )
    print(f"{args.stage} finished in {elapsed:.1f} s", flush=True)


if __name__ == "__main__":
    main()
