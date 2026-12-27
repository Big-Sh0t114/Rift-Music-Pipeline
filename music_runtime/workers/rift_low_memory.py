"""CPU-only, demand-loaded RIFT V3 weights for the isolated inference worker."""

from __future__ import annotations

import gc
import mmap
import os
import sys
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode


@dataclass(frozen=True)
class _Checkpoint:
    path: Path
    size: int
    mtime_ns: int

    @contextmanager
    def open(self):
        with self.path.open("rb") as file:
            stat = os.fstat(file.fileno())
            if (stat.st_size, stat.st_mtime_ns) != (self.size, self.mtime_ns):
                raise OSError("RIFT checkpoint changed during inference.")
            yield file


@dataclass(frozen=True)
class _Weight:
    shape: torch.Size
    dtype: torch.dtype
    offset: int
    nbytes: int

    @classmethod
    def from_tensor(cls, tensor, size):
        offset = getattr(tensor.untyped_storage(), "_checkpoint_offset", None)
        if offset is None or not tensor.is_contiguous() or tensor.is_quantized:
            raise ValueError("Expected contiguous tensors in a PyTorch ZIP checkpoint.")
        offset += tensor.storage_offset() * tensor.element_size()
        if offset < 0 or offset + tensor.nbytes > size:
            raise ValueError("Invalid checkpoint tensor range.")
        return cls(tensor.shape, tensor.dtype, offset, tensor.nbytes)

    def read(self, file):
        if not self.nbytes:
            return torch.empty(self.shape, dtype=self.dtype, device="cpu")
        # Map only this tensor. frombuffer owns the view until the block
        # finishes. Private writes cannot change the original checkpoint.
        padding = self.offset % mmap.ALLOCATIONGRANULARITY
        view = mmap.mmap(
            file.fileno(), self.nbytes + padding, access=mmap.ACCESS_COPY, offset=self.offset - padding,
        )
        value = torch.frombuffer(view, dtype=self.dtype, offset=padding).reshape(self.shape)
        # Match load_state_dict's copy into the upstream FP32 CPU model.
        return value.float() if value.is_floating_point() else value


class _Block(nn.Module):
    """Bind one block's weights for just its forward, including on failed calls."""

    def __init__(self, block, checkpoint, weights):
        super().__init__()
        self.block = block
        self.checkpoint = checkpoint
        self.weights = weights

    def forward(self, *args, **kwargs):
        with self.checkpoint.open() as file:
            params = {key: weight.read(file) for key, weight in self.weights.items()}
        return torch.func.functional_call(self.block, params, args, kwargs, strict=True)


def _load_svc(infer, path: Path):
    # Windows copy-on-write mmap reserves commit for the entire training
    # checkpoint, including optimizer states. FakeTensorMode only reads its index.
    stat = path.stat()
    source = _Checkpoint(path, stat.st_size, stat.st_mtime_ns)
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            if item.compress_type != zipfile.ZIP_STORED:
                raise ValueError("Compressed RIFT checkpoints cannot be streamed.")
            if item.filename.endswith("/byteorder") and archive.read(item) != sys.byteorder.encode():
                raise ValueError("Incompatible RIFT checkpoint byte order.")
    with FakeTensorMode():
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state, speakers, cfg, dataset = infer.extract_state_dict(checkpoint)
        weights = {k: _Weight.from_tensor(t, source.size) for k, t in state.items()}
    del state, checkpoint

    # Keep computed, non-persistent buffers such as rotary frequencies on CPU.
    def defer_linear(module, name, value):
        if isinstance(module, nn.Linear) and value is not None:
            return nn.Parameter(torch.empty_like(value, device="meta"), requires_grad=False)

    with nn.modules.module.register_module_parameter_registration_hook(defer_linear):
        model = infer.RF(transformer=infer.DiT(num_speaker=len(speakers), **cfg))
    blocks = model.transformer.transformer_blocks
    prefix = "transformer.transformer_blocks."
    with source.open() as file:
        model.load_state_dict({
            k: torch.empty(w.shape, dtype=w.dtype, device="meta") if k.startswith(prefix) else w.read(file).clone()
            for k, w in weights.items()
        }, strict=True, assign=True)
    for index, block in enumerate(blocks):
        start = f"{prefix}{index}."
        blocks[index] = _Block(block, source, {k[len(start):]: w for k, w in weights.items() if k.startswith(start)})
    return model.eval(), speakers, dataset


class _ContentEncoder:
    def __init__(self, factory):
        self.factory = factory

    def __call__(self, audio):
        encoder = self.factory.from_pretrained("pretrained/content-vec-best").eval()
        self.config = encoder.config
        try:
            return encoder(audio)
        finally:
            del encoder
            gc.collect()


def _pitch_extractor(infer):
    from rift_svc.rmvpe import E2E0, MEL_FMAX, MEL_FMIN, MelSpectrogram, N_MELS, SAMPLE_RATE, WINDOW_LENGTH

    class Pitch(infer.RMVPE):
        # Keep upstream resampling, padding, and decoding. Materialize E2E0
        # only for pitch inference, so it never overlaps the content encoder.
        def __init__(self):
            self.resample_kernel = {}
            self.mel_extractor = MelSpectrogram(N_MELS, SAMPLE_RATE, WINDOW_LENGTH, 160, None, MEL_FMIN, MEL_FMAX)

        def model(self, mel):
            gc.collect()
            with torch.device("meta"):
                network = E2E0(4, 1, (2, 2))
            state = torch.load("pretrained/rmvpe/model.pt", map_location="cpu", weights_only=True, mmap=True)
            network.load_state_dict(state["model"], strict=True, assign=True)
            try:
                return network.eval()(mel)
            finally:
                del network, state
                gc.collect()

    return Pitch()


def load_models(infer, path: Path):
    model, speakers, dataset = _load_svc(infer, path)
    cpu = torch.device("cpu")
    vocoder = infer.NsfHifiGAN("pretrained/nsf_hifigan_44.1k_hop512_128bin_2024.02/model.ckpt", device=cpu)
    pitch = _pitch_extractor(infer)
    gc.collect()
    encoder = _ContentEncoder(infer.HubertModelWithFinalProj)
    return model, vocoder, pitch, encoder, infer.RMSExtractor(), speakers, dataset
