"""Comprehensive CPU unit test suite for AshMoTV-H3-StyleSuite.

Runs standalone without a live ComfyUI installation or GPU:
    python tests/test_ashmotv_h3_stylesuite.py -v
"""

from __future__ import annotations

import importlib
import inspect
import math
import os
import sys
import types
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARENT = os.path.dirname(ROOT)
PKG_NAME = os.path.basename(ROOT)


# ---------------------------------------------------------------------------
# Lightweight ComfyUI V3 + MiniMax H3 stubs
# ---------------------------------------------------------------------------

if not hasattr(F, "rms_norm"):
    def _rms_norm_fallback(x, normalized_shape, weight=None, eps=1e-6):
        y = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + (eps or 1e-6))
        if weight is not None:
            y = y * weight
        return y
    F.rms_norm = _rms_norm_fallback


class _FakeRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps


def _install_comfy_stubs():
    comfy = types.ModuleType("comfy")
    mm = types.ModuleType("comfy.model_management")
    mm.in_training = False
    mm.cast_to = lambda t, device=None, dtype=None: t.to(device=device, dtype=dtype) if dtype else t.to(device=device)
    mm.cast_to_device = lambda t, device, dtype: t.to(device=device, dtype=dtype)
    mm.load_models_gpu = lambda models: None
    mm.soft_empty_cache = lambda: None

    utils = types.ModuleType("comfy.utils")
    utils.common_upscale = lambda x, w, h, *a, **kw: F.interpolate(
        x, size=(h, w), mode="bilinear", align_corners=False
    )

    qo = types.ModuleType("comfy.quant_ops")
    class _CK:
        @staticmethod
        def _apply_rope(x, rope_freqs, rot_dim):
            tb = rope_freqs[0]
            half = rot_dim // 2
            xr = x[..., :rot_dim].to(tb.dtype)
            x1, x2 = xr[..., :half], xr[..., half:]
            o1 = x1 * tb[..., 0, 0] + x2 * tb[..., 0, 1]
            o2 = x2 * tb[..., 1, 1] + x1 * tb[..., 1, 0]
            rot_out = torch.cat((o1, o2), dim=-1).to(x.dtype)
            if rot_dim == x.shape[-1]:
                return rot_out
            return torch.cat((rot_out, x[..., rot_dim:]), dim=-1)

        @staticmethod
        def rms_rope_split_half(q, k, rope_freqs, qw, kw, epsilon=1e-6, rot_dim=None):
            d = q.shape[-1]
            rot = d if rot_dim is None else rot_dim
            qn = F.rms_norm(q, (d,), weight=qw.to(q.dtype), eps=epsilon)
            kn = F.rms_norm(k, (d,), weight=kw.to(k.dtype), eps=epsilon)
            return _CK._apply_rope(qn, rope_freqs, rot), _CK._apply_rope(kn, rope_freqs, rot)

        @staticmethod
        def rms_rope_split_half_(q, k, rope_freqs, qw, kw, epsilon=1e-6, rot_dim=None):
            q2, k2 = _CK.rms_rope_split_half(q, k, rope_freqs, qw, kw, epsilon, rot_dim)
            q.copy_(q2)
            k.copy_(k2)
            return q, k
    qo.ck = _CK

    attn_mod = types.ModuleType("comfy.ldm.modules.attention")
    def _opt_attn(q, k, v, heads, preferred_attention=None, mask=None, skip_reshape=False, transformer_options=None):
        m = mask.float() if mask is not None else None
        out = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), attn_mask=m)
        return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], heads * q.shape[-1]).to(q.dtype)
    attn_mod.optimized_attention = _opt_attn

    minimax_model = types.ModuleType("comfy.ldm.minimax.model")
    class DiTBlock:
        def forward(self, x, attention=None):
            pass
    minimax_model.DiTBlock = DiTBlock
    minimax_model.time_shift_sigma = lambda s, sv, sa: s
    def _rope_rotation_table(freqs, dtype):
        s, half = freqs.shape[0], freqs.shape[1]
        c = torch.cos(freqs).to(dtype).view(1, s, 1, half)
        sn = torch.sin(freqs).to(dtype).view(1, s, 1, half)
        tb = torch.zeros((1, s, 1, half, 2, 2), dtype=dtype, device=freqs.device)
        tb[..., 0, 0] = c
        tb[..., 0, 1] = -sn
        tb[..., 1, 0] = sn
        tb[..., 1, 1] = c
        return tb
    minimax_model.rope_rotation_table = _rope_rotation_table

    mb = types.ModuleType("comfy.model_base")
    class MiniMaxH3:
        pass
    class MiniMaxH3Image(MiniMaxH3):
        pass
    mb.MiniMaxH3 = MiniMaxH3
    mb.MiniMaxH3Image = MiniMaxH3Image

    pe = types.ModuleType("comfy.patcher_extension")
    class WrappersMP:
        DIFFUSION_MODEL = "diffusion_model"
        APPLY_MODEL = "apply_model"
    pe.WrappersMP = WrappersMP

    nh = types.ModuleType("node_helpers")
    nh.conditioning_set_values = lambda cond, vals: [[t, dict(e, **vals)] for t, e in cond]

    class _Port:
        def __init__(self, io_type, id=None, display_name=None, optional=False, **kw):
            self.io_type = io_type
            self.id = id
            self.display_name = display_name
            self.optional = optional
            self.tooltip = kw.get("tooltip", "")
            self.kw = kw

    class _TypeFactory:
        def __init__(self, io_type):
            self.io_type = io_type
        def Input(self, id, **kw):
            return _Port(self.io_type, id=id, **kw)
        def Output(self, id=None, display_name=None, **kw):
            return _Port(self.io_type, id=id, display_name=display_name, **kw)

    class _Schema:
        def __init__(self, node_id, display_name, description, category, inputs=None, outputs=None,
                     search_aliases=None, is_deprecated=False):
            self.node_id = node_id
            self.display_name = display_name
            self.description = description
            self.category = category
            self.inputs = inputs or []
            self.outputs = outputs or []
            self.search_aliases = search_aliases or []
            self.is_deprecated = is_deprecated

    class _NodeOutput(tuple):
        def __new__(cls, *args):
            return super().__new__(cls, args)

    class _ComfyNode:
        pass

    class _ComfyExtension:
        pass

    io_mod = types.SimpleNamespace(
        Schema=_Schema, NodeOutput=_NodeOutput, ComfyNode=_ComfyNode,
        Custom=lambda name: _TypeFactory(name),
        Model=_TypeFactory("MODEL"), Vae=_TypeFactory("VAE"), Clip=_TypeFactory("CLIP"),
        Image=_TypeFactory("IMAGE"), Mask=_TypeFactory("MASK"), Conditioning=_TypeFactory("CONDITIONING"),
        Int=_TypeFactory("INT"), Float=_TypeFactory("FLOAT"), String=_TypeFactory("STRING"),
        Boolean=_TypeFactory("BOOLEAN"), Combo=_TypeFactory("COMBO"),
    )
    latest = types.ModuleType("comfy_api.latest")
    latest.ComfyExtension = _ComfyExtension
    latest.io = io_mod
    comfy_api = types.ModuleType("comfy_api")
    comfy_api.latest = latest

    comfy.model_management = mm
    comfy.utils = utils
    comfy.quant_ops = qo
    comfy.model_base = mb
    comfy.patcher_extension = pe
    for k, m in {
        "comfy": comfy,
        "comfy.model_management": mm,
        "comfy.utils": utils,
        "comfy.quant_ops": qo,
        "comfy.ldm": types.ModuleType("comfy.ldm"),
        "comfy.ldm.modules": types.ModuleType("comfy.ldm.modules"),
        "comfy.ldm.modules.attention": attn_mod,
        "comfy.ldm.minimax": types.ModuleType("comfy.ldm.minimax"),
        "comfy.ldm.minimax.model": minimax_model,
        "comfy.model_base": mb,
        "comfy.patcher_extension": pe,
        "node_helpers": nh,
        "comfy_api": comfy_api,
        "comfy_api.latest": latest,
    }.items():
        sys.modules[k] = m


_install_comfy_stubs()
if PARENT not in sys.path:
    sys.path.insert(0, PARENT)

pkg = importlib.import_module(PKG_NAME)
hs = pkg.hs
hp = pkg.hp
st = pkg.st
sw = pkg.sw
pr = pkg.pr
auto_st = pkg.auto_st
ad = pkg.ad


# ---------------------------------------------------------------------------
# Reusable Fake H3 DiT (supports 3D video pos_ids and 2D image pos_ids)
# ---------------------------------------------------------------------------

class FakeLayout:
    def __init__(self, segments, position_ids, signature):
        self.segments = segments
        self.position_ids = position_ids
        self.signature = signature
        self.seq_len = int(position_ids.shape[0])


class FakeAttn(nn.Module):
    def __init__(self, dim=32, heads=4):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.comfy_attention = None
        self.qkv_proj = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)
        self.q_norm = _FakeRMSNorm(self.head_dim)
        self.k_norm = _FakeRMSNorm(self.head_dim)

    def forward(self, h, rope_freqs=None, transformer_options={}):
        s = h.shape[0]
        q, k, v = self.qkv_proj(h).split(self.heads * self.head_dim, dim=-1)
        q = q.view(1, s, self.heads, self.head_dim)
        k = k.view(1, s, self.heads, self.head_dim)
        v = v.view(s, self.heads, self.head_dim)
        rot = rope_freqs.shape[-3] * 2 if rope_freqs is not None else self.head_dim
        q, k = sys.modules["comfy.quant_ops"].ck.rms_rope_split_half(
            q, k, rope_freqs, self.q_norm.weight, self.k_norm.weight, epsilon=self.q_norm.eps, rot_dim=rot
        )
        out = hs._sdpa(self, q[0], k[0], v, transformer_options)
        return self.out_proj(out.squeeze(0))


class FakeBlock(nn.Module):
    def __init__(self, idx, dim=32, heads=4):
        super().__init__()
        self.idx = idx
        self.attn = FakeAttn(dim, heads)

    def forward(self, args):
        attn_fn = args.get("attention", self.attn)
        return attn_fn(args["h"], rope_freqs=args["rope_freqs"], transformer_options=args["transformer_options"])


class FakeDM(nn.Module):
    def __init__(self, n_blocks=3, dim=32, heads=4, is_image=False, pos_dims=3):
        super().__init__()
        self.blocks = nn.ModuleList([FakeBlock(i, dim, heads) for i in range(n_blocks)])
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.is_image = is_image
        self.pos_dims = pos_dims
        self.audio_latents_dim = 0 if is_image else 8
        self.sigma_shift_video = 1.0
        self.sigma_shift_audio = 1.0
        self.in_proj = nn.Linear(4, dim)
        self.out_proj = nn.Linear(dim, 4)

    def preprocess_text_embeds(self, raw):
        return raw

    def rope_freqs(self, pos, device):
        half = 3 if self.pos_dims == 3 else 2
        return torch.linspace(0.0, 0.5, pos.shape[0], device=device).unsqueeze(1).expand(pos.shape[0], half)

    def forward(self, x, ts, context=None, transformer_options={}, minimax_payload={}):
        vid = x[0] if isinstance(x, (list, tuple)) else x
        is_4d = (vid.ndim == 4)
        if is_4d:
            _, c, h_lat, w_lat = vid.shape
            t_lat = 1
            tokens_vid = vid.permute(0, 2, 3, 1).reshape(h_lat * w_lat, c)
        else:
            _, c, t_lat, h_lat, w_lat = vid.shape
            tokens_vid = vid.permute(0, 2, 3, 4, 1).reshape(t_lat * h_lat * w_lat, c)

        txt_len = context.shape[1] if context is not None else 4
        ref_extra = minimax_payload.get("ref_video_tokens", 0)
        ref_extra_frames = minimax_payload.get("ref_video_frames", 1)

        segments = [(0, txt_len, "text")]
        pos_parts = [torch.zeros((txt_len, self.pos_dims), dtype=torch.float64)]
        cur = txt_len
        if ref_extra > 0:
            segments.append((cur, cur + ref_extra, "ref_img"))
            rp = torch.zeros((ref_extra, self.pos_dims), dtype=torch.float64)
            if self.pos_dims == 3 and ref_extra_frames > 1:
                per_f = max(1, ref_extra // ref_extra_frames)
                for fi in range(ref_extra_frames):
                    rp[fi * per_f:(fi + 1) * per_f, 0] = float(fi)
            pos_parts.append(rp)
            cur += ref_extra

        va = cur
        vb = cur + tokens_vid.shape[0]
        segments.append((va, vb, "image" if self.is_image else "video"))
        vp = torch.zeros((tokens_vid.shape[0], self.pos_dims), dtype=torch.float64)
        idx = 0
        for fi in range(t_lat):
            for yi in range(h_lat):
                for xi in range(w_lat):
                    if self.pos_dims == 3:
                        vp[idx, 0], vp[idx, 1], vp[idx, 2] = fi, yi, xi
                    else:
                        vp[idx, 0], vp[idx, 1] = yi, xi
                    idx += 1
        pos_parts.append(vp)
        pos_ids = torch.cat(pos_parts, dim=0)
        layout = FakeLayout(segments, pos_ids, ("sig", t_lat, h_lat, w_lat, cur))
        transformer_options["minimax_h3_layout"] = layout

        gen = torch.Generator().manual_seed(12345 + vb)
        h_seq = torch.randn((vb, self.dim), generator=gen, dtype=vid.dtype)
        h_seq[va:vb] = self.in_proj(tokens_vid)
        freqs = self.rope_freqs(pos_ids, vid.device)
        rope_full = sys.modules["comfy.ldm.minimax.model"].rope_rotation_table(freqs, vid.dtype)

        replace = (transformer_options.get("patches_replace") or {}).get("dit", {})
        for i, blk in enumerate(self.blocks):
            patch = replace.get(("double_block", i))
            a = {"h": h_seq, "rope_freqs": rope_full, "transformer_options": transformer_options}
            h_seq = patch(a, {"original_block": blk.forward}) if patch is not None else blk.forward(a)

        out_tok = self.out_proj(h_seq[va:vb])
        if is_4d:
            return out_tok.reshape(1, h_lat, w_lat, c).permute(0, 3, 1, 2)
        out_vid = out_tok.reshape(1, t_lat, h_lat, w_lat, c).permute(0, 4, 1, 2, 3)
        return [out_vid, x[1]] if isinstance(x, (list, tuple)) else out_vid


class FakePatcher:
    def __init__(self, dm):
        cls_m = sys.modules["comfy.model_base"].MiniMaxH3Image if dm.is_image else sys.modules["comfy.model_base"].MiniMaxH3
        self.model = cls_m()
        self.model.diffusion_model = dm
        self.model.model_sampling = types.SimpleNamespace(timestep=lambda s: s)
        self.model.get_dtype_inference = lambda: torch.float32
        self.model_options = {"transformer_options": {"patches_replace": {"dit": {}}}}
        self.wrappers = []

    def clone(self):
        return self

    def get_model_object(self, name):
        return self.model.diffusion_model

    def add_wrapper(self, kind, fn):
        self.wrappers.append((kind, fn))

    def set_model_patch_replace(self, patch, kind, block_type, idx):
        self.model_options["transformer_options"]["patches_replace"].setdefault(kind, {})[(block_type, idx)] = patch


class FakeExecutor:
    def __init__(self, base_model):
        self.class_obj = base_model
        self.calls = 0

    def __call__(self, x, t, c_concat, c_crossattn, control, transformer_options, **kwargs):
        self.calls += 1
        return self.class_obj.diffusion_model(
            x, t, context=c_crossattn, transformer_options=transformer_options,
            minimax_payload=kwargs.get("minimax_payload") or {},
        )


def _make_opts(mp, sigma=0.5):
    opts = dict(mp.model_options["transformer_options"])
    opts["sample_sigmas"] = torch.linspace(1.0, 0.0, 11)
    opts["sigmas"] = torch.tensor([sigma])
    return opts


# ---------------------------------------------------------------------------
# 1. Target Mask (VFX Masked Material / Style Replacement)
# ---------------------------------------------------------------------------

class TestTargetMaskVFX(unittest.TestCase):
    def test_resample_temporal_invert_feather_outside(self):
        # Single-frame left-half mask expanded to 4 frames
        m = torch.zeros(8, 8)
        m[:, :4] = 1.0
        g = hs._resample_target_mask_thw(m, n_frames=4, nh=4, nw=4)
        self.assertEqual(tuple(g.shape), (4, 4, 4))
        self.assertTrue(torch.allclose(g[:, :, :2], torch.ones(4, 4, 2)))
        self.assertTrue(torch.allclose(g[:, :, 2:], torch.zeros(4, 4, 2)))

        g_inv = hs._resample_target_mask_thw(m, n_frames=4, nh=4, nw=4, invert=True)
        self.assertTrue(torch.allclose(g_inv[:, :, :2], torch.zeros(4, 4, 2)))
        self.assertTrue(torch.allclose(g_inv[:, :, 2:], torch.ones(4, 4, 2)))

        g_out = hs._resample_target_mask_thw(m, n_frames=2, nh=4, nw=4, outside_scale=0.25)
        self.assertAlmostEqual(float(g_out[0, 0, 3]), 0.25, places=5)
        self.assertAlmostEqual(float(g_out[0, 0, 0]), 1.0, places=5)

    def test_target_mask_preserves_unmasked_region_strictly(self):
        torch.manual_seed(11)
        x_vid = torch.randn(1, 4, 3, 4, 4)
        x_aud = torch.randn(1, 8, 2, 2)
        ref_lat = torch.randn(1, 4, 1, 4, 4) * 3.0 + 2.0
        ctx = torch.randn(1, 4, 32)
        tmask = torch.zeros(3, 8, 8)
        tmask[:, :, :4] = 1.0  # left 2 cols in 4x4 latent

        # Masked color calibration must leave right half (cols 2..3) 100% untouched
        cal = hs.color_calibrate(x_vid, ref_lat, strength=0.9, target_mask=tmask)
        self.assertTrue(torch.allclose(cal[:, :, :, :, 2:], x_vid[:, :, :, :, 2:], atol=1e-6))
        self.assertFalse(torch.allclose(cal[:, :, :, :, :2], x_vid[:, :, :, :, :2], atol=1e-2))

        # Masked Output AdaIN must leave weight=0 tokens 100% untouched
        rows = torch.randn(3 * 16, 16)
        w = torch.zeros(3 * 16)
        w[:24] = 1.0
        mean_r, var_r = torch.full((16,), 5.0), torch.full((16,), 4.0)
        ad = hs.adain_spatial_only(rows, 3, mean_r, var_r, strength=1.0, weights=w)
        self.assertTrue(torch.allclose(ad[24:], rows[24:], atol=1e-6))
        self.assertFalse(torch.allclose(ad[:24], rows[:24], atol=1e-2))

        # Full forward pass with target_mask + lock_bg + ref_video_end_percent
        with torch.no_grad():
            dm = FakeDM(n_blocks=2, is_image=False, pos_dims=3)
            mp = FakePatcher(dm)
            cfg = hs.SharedConfig(
                share_mode="fixed", ref_share_start=0.5, ref_share_end=0.5,
                output_adain=0.5, output_adain_schedule="constant",
                color_calibration=0.5, color_calibration_schedule="constant",
                ref_video_end_percent=0.3, target_mask_lock_bg=True,
            )
            st_obj, _ = hs.register(mp, cfg, ref_lat, target_mask=tmask)
            out = st_obj.apply_model_wrapper(
                FakeExecutor(mp.model), [x_vid, x_aud], torch.tensor([0.5]), None, ctx, None,
                _make_opts(mp, 0.5), minimax_payload={"ref_video_tokens": 8, "ref_video_frames": 2},
            )
            self.assertEqual(out[0].shape, x_vid.shape)
            self.assertTrue(torch.isfinite(out[0]).all())
            self.assertIn("target_mask", st_obj.logged)
            self.assertIn("ref_video_cut", st_obj.logged)


# ---------------------------------------------------------------------------
# 2. Multi-Frame Animated Reference Stream
# ---------------------------------------------------------------------------

class TestAnimatedReference(unittest.TestCase):
    def test_frame_index_modes(self):
        self.assertEqual([hs.map_ref_frame_index(f, 6, 3, "cycle") for f in range(6)], [0, 1, 2, 0, 1, 2])
        self.assertEqual([hs.map_ref_frame_index(f, 7, 3, "pingpong") for f in range(7)], [0, 1, 2, 1, 0, 1, 2])
        self.assertEqual([hs.map_ref_frame_index(f, 5, 3, "stretch") for f in range(5)], [0, 0, 1, 2, 2])
        jit = [hs.map_ref_frame_index(f, 10, 4, "jitter", seed=9) for f in range(10)]
        self.assertTrue(all(jit[i] != jit[i - 1] for i in range(1, len(jit))))

    def test_multiframe_bank_and_forward(self):
        torch.manual_seed(22)
        with torch.no_grad():
            dm = FakeDM(n_blocks=2, is_image=False, pos_dims=3)
            mp = FakePatcher(dm)
            anim_ref = torch.randn(1, 4, 4, 4, 4)
            x_vid = torch.randn(1, 4, 3, 4, 4)
            x_aud = torch.randn(1, 8, 2, 2)
            ctx = torch.randn(1, 4, 32)
            for share_mode in ("fixed", "bias"):
                dm_i = FakeDM(n_blocks=2, is_image=False, pos_dims=3)
                mp_i = FakePatcher(dm_i)
                cfg = hs.SharedConfig(
                    share_mode=share_mode, ref_share_start=0.4, ref_share_end=0.4,
                    animated_ref_mode="pingpong", animated_ref_speed=1.0,
                )
                st_obj, _ = hs.register(mp_i, cfg, anim_ref)
                out = st_obj.apply_model_wrapper(
                    FakeExecutor(mp_i.model), [x_vid, x_aud], torch.tensor([0.5]), None, ctx, None,
                    _make_opts(mp_i, 0.5),
                )
                self.assertEqual(st_obj.ref_n_frames, 4)
                self.assertEqual(st_obj.ref_rows_per_frame, 16)
                self.assertEqual(out[0].shape, x_vid.shape)
                self.assertTrue(torch.isfinite(out[0]).all())


# ---------------------------------------------------------------------------
# 3. Anti-Reference Repulsion
# ---------------------------------------------------------------------------

class TestAntiReference(unittest.TestCase):
    def test_repel_norm_safe_never_inflates_energy(self):
        torch.manual_seed(3)
        out_f = torch.randn(1, 16, 4, 8)
        nat_f = torch.randn(1, 16, 4, 8)
        anti_f = torch.randn(1, 16, 4, 8) * 10.0
        rep = hs._repel_norm_safe(out_f, nat_f, anti_f, strength_w=2.0)
        self.assertTrue(torch.all(rep.norm(dim=-1) <= out_f.norm(dim=-1) + 1e-4))

    def test_single_pass_and_two_pass_cfg_and_masked(self):
        torch.manual_seed(33)
        x_vid = torch.randn(1, 4, 2, 4, 4)
        x_aud = torch.randn(1, 8, 2, 2)
        ref_lat = torch.randn(1, 4, 1, 4, 4)
        anti_lat = torch.randn(1, 4, 1, 4, 4)
        ctx = torch.randn(1, 4, 32)
        tmask = torch.zeros(2, 8, 8)
        tmask[:, :, :4] = 1.0

        with torch.no_grad():
            for mode, expect_calls in (("single_pass_fast", 1), ("two_pass_cfg", 2)):
                dm = FakeDM(n_blocks=2, is_image=False, pos_dims=3)
                mp = FakePatcher(dm)
                cfg = hs.SharedConfig(
                    share_mode="fixed", ref_share_start=0.35, ref_share_end=0.35,
                    anti_ref_strength=0.7, anti_ref_mode=mode, anti_ref_end_percent=0.8,
                )
                st_obj, _ = hs.register(mp, cfg, ref_lat, target_mask=tmask,
                                        anti_ref=hs.extra_reference(anti_lat))
                ex = FakeExecutor(mp.model)
                out = st_obj.apply_model_wrapper(
                    ex, [x_vid, x_aud], torch.tensor([0.5]), None, ctx, None, _make_opts(mp, 0.5)
                )
                self.assertEqual(ex.calls, expect_calls)
                self.assertEqual(out[0].shape, x_vid.shape)
                self.assertTrue(torch.isfinite(out[0]).all())


# ---------------------------------------------------------------------------
# 4. Head Profile Polarity (Style vs Content Identity Lock)
# ---------------------------------------------------------------------------

class TestHeadProfilePolarity(unittest.TestCase):
    def test_polarity_flip_stream_and_pic(self):
        purity = torch.tensor([
            [0.9, -0.8, 0.4, -0.6],
            [0.7, -0.9, 0.2, -0.5],
        ])
        w_style = hp.compute_stream_head_weights(
            purity, mode="hard_top_k", keep_frac=0.5, preserve_share=False, polarity="style"
        )
        w_content = hp.compute_stream_head_weights(
            purity, mode="hard_top_k", keep_frac=0.5, preserve_share=False, polarity="content"
        )
        self.assertEqual(float(w_style[0, 0]), 1.0)
        self.assertEqual(float(w_style[0, 1]), 0.0)
        self.assertEqual(float(w_content[0, 0]), 0.0)
        self.assertEqual(float(w_content[0, 1]), 1.0)

        k_style = hp.compute_pic_head_keep(purity, mode="content_heads", keep_frac=0.5, polarity="style")
        k_content = hp.compute_pic_head_keep(purity, mode="content_heads", keep_frac=0.5, polarity="content")
        self.assertEqual(float(k_style[0, 0]), 1.0)
        self.assertEqual(float(k_content[0, 1]), 1.0)
        self.assertEqual(float(k_content[0, 0]), 0.0)

    def test_bundled_profile_loads_cleanly(self):
        profs = hp.list_profiles()
        self.assertIn("h3_probe_avg.json", profs)
        path = hp.resolve_profile_path("h3_probe_avg.json")
        prof = hp.load_profile(path)
        self.assertEqual(tuple(prof["stream_purity"].shape), (50, 56))
        self.assertEqual(tuple(prof["pic_purity"].shape), (50, 56))


# ---------------------------------------------------------------------------
# 5. Output AdaIN, preserve_luma & Colour Calibration
# ---------------------------------------------------------------------------

class TestAdaINAndPreserveLuma(unittest.TestCase):
    def test_preserve_luma_keeps_brightness_in_adain_and_color(self):
        torch.manual_seed(5)
        x = torch.randn(32, 16) + 2.0
        mean_r = torch.full((16,), -4.0)
        var_r = torch.full((16,), 0.25)
        ad_luma = hs.adain_rows(x, mean_r, var_r, strength=1.0, preserve_luma=1.0)
        self.assertTrue(torch.allclose(ad_luma.norm(dim=-1), x.norm(dim=-1), atol=1e-4))

        bright_vid = torch.full((1, 4, 2, 4, 4), 2.5) + 0.3 * torch.randn(1, 4, 2, 4, 4)
        dark_ref = torch.full((1, 4, 1, 4, 4), -4.0) + 0.2 * torch.randn(1, 4, 1, 4, 4)
        cal_luma = hs.color_calibrate(bright_vid, dark_ref, strength=1.0, preserve_luma=1.0)
        self.assertTrue(torch.allclose(cal_luma.mean(dim=1), bright_vid.mean(dim=1), atol=1e-5))


# ---------------------------------------------------------------------------
# 6. MiniMax-H3-Image Support (2D position_ids, 4D/5D latent align, I2I cut)
# ---------------------------------------------------------------------------

class TestH3ImageSupport(unittest.TestCase):
    def test_h3_image_2d_pos_ids_adain_mask_and_i2i_cut(self):
        torch.manual_seed(6)
        with torch.no_grad():
            dm = FakeDM(n_blocks=2, is_image=True, pos_dims=2)
            mp = FakePatcher(dm)
            ref_5d = torch.randn(1, 4, 1, 4, 4)  # 5D VAE output must align to 4D x_img
            x_4d = torch.randn(1, 4, 4, 4)
            ctx = torch.randn(1, 4, 32)
            rmask = torch.zeros(1, 1, 8, 8)
            rmask[:, :, :4, :4] = 1.0
            cfg = hs.SharedConfig(
                share_mode="fixed", ref_share_start=0.35, ref_share_end=0.35,
                output_adain=0.4, output_adain_schedule="constant",
                color_calibration=0.4, color_calibration_schedule="constant", preserve_luma=0.7,
                ref_video_end_percent=0.4, cut_ref_images=True,
                nvqg=0.3, nvqg_leak="query_swap", nvqg_end_percent=0.9,
            )
            st_obj, _ = hs.register(mp, cfg, ref_5d, ref_mask=rmask, is_image_model=True)
            out = st_obj.apply_model_wrapper(
                FakeExecutor(mp.model), x_4d, torch.tensor([0.3]), None, ctx, None,
                _make_opts(mp, 0.3), minimax_payload={"ref_video_tokens": 16, "ref_video_frames": 1},
            )
            self.assertEqual(out.shape, x_4d.shape)
            self.assertTrue(torch.isfinite(out).all())
            self.assertIn("ref_video_cut", st_obj.logged)


# ---------------------------------------------------------------------------
# 7. StyleComposer, Preserve Motion, Ref Video Cut & Regression Checks
# ---------------------------------------------------------------------------

class TestCoreMathRegressions(unittest.TestCase):
    def test_composer_key_adain_and_cap_and_hotspot(self):
        torch.manual_seed(7)
        kg = torch.randn(32, 4, 8) * 2.0 + 3.0
        kr = torch.randn(24, 4, 8) * 0.5 - 1.5
        al = hs.key_adain(kg, kr, strength=1.0)
        self.assertTrue(torch.allclose(al.mean(dim=0), kr.mean(dim=0), atol=1e-4))
        self.assertTrue(torch.allclose(al.var(dim=0, unbiased=False), kr.var(dim=0, unbiased=False), atol=1e-3))

        cfg = hs.SharedConfig(composer_cap_early=0.25, composer_cap_mid=0.5, composer_cap_late=1.0)
        self.assertAlmostEqual(hs.composer_cap(cfg, 0.1), 0.25)
        self.assertAlmostEqual(hs.composer_cap(cfg, 0.5), 0.50)
        self.assertAlmostEqual(hs.composer_cap(cfg, 0.8), 1.00)

        a_nat = torch.tensor([[0.1], [0.1], [0.1], [0.9]])
        hs_w = hs.hotspot_share(a_nat, alpha=0.3, ratio=2.0, floor=0.1)
        self.assertAlmostEqual(float(hs_w[0, 0]), 0.3, places=5)
        self.assertLess(float(hs_w[3, 0]), 0.3)

    def test_temporal_static_preserves_frame_deltas(self):
        torch.manual_seed(8)
        vid = torch.randn(1, 3 * 8, 16)
        base = hs.temporal_static(vid, n_frames=3, preserve=1.0)
        ref = torch.randn_like(vid)
        blended = vid + 0.5 * (ref - base)
        v3 = vid.view(1, 3, 8, 16)
        b3 = blended.view(1, 3, 8, 16)
        # Difference from frame 0 to frame 1 includes 100% of native frame delta + 0.5 * ref delta
        expected_delta = (v3[:, 1] - v3[:, 0]) + 0.5 * (ref.view(1, 3, 8, 16)[:, 1] - ref.view(1, 3, 8, 16)[:, 0])
        self.assertTrue(torch.allclose(b3[:, 1] - b3[:, 0], expected_delta, atol=1e-5))

    def test_ref_video_rows_skip_images_unless_enabled(self):
        pos = torch.zeros((20, 3), dtype=torch.float64)
        pos[4:8, 0] = 0.0  # single-frame ref_img
        pos[8:12, 0] = torch.tensor([0.0, 0.0, 1.0, 1.0])  # multi-frame ref_video
        layout = FakeLayout([(0, 4, "text"), (4, 8, "ref_img"), (8, 12, "ref_img"), (12, 20, "video")], pos, ("s",))
        self.assertEqual(hs.ref_video_rows(layout, include_images=False), [(8, 12)])
        self.assertEqual(hs.ref_video_rows(layout, include_images=True), [(4, 8), (8, 12)])


    def test_cut_ref_video_vision_releases_source_vlm_tokens_and_protects_style_span(self):
        # Text segment length 10: [0:3] = <Video 1> vision (tag=0), [3:6] = prompt text (tag=1), [6:10] = style pic (tag=0)
        tags = torch.tensor([0, 0, 0, 1, 1, 1, 0, 0, 0, 0], dtype=torch.long)
        src_rows = hs.source_vision_rows(tags, style_span=(6, 10))
        self.assertEqual(src_rows.tolist(), [0, 1, 2])

        # Verify ref_video_cut slices BOTH ref_img latent rows AND source VLM vision rows [0, 1, 2], keeping [6:10]
        dm = FakeDM(n_blocks=2, is_image=False, pos_dims=3)
        mp = FakePatcher(dm)
        cfg = hs.SharedConfig(
            share_mode="fixed", ref_share_start=0.3, ref_share_end=0.3,
            ref_video_end_percent=0.3, cut_ref_video_vision=True,
        )
        ref_lat = torch.randn(1, 4, 1, 4, 4)
        st_obj, _ = hs.register(mp, cfg, ref_lat, style_token_span=(6, 10), style_cond_len=10)
        st_obj.progress = 0.5
        st_obj.mode = "inject"
        st_obj.source_vis_rows = src_rows

        pos = torch.zeros((24, 3), dtype=torch.float64)
        pos[10:16, 0] = torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        layout = FakeLayout([(0, 10, "text"), (10, 16, "ref_img"), (16, 24, "video")], pos, ("s",))
        keep, w = st_obj.ref_video_cut(0, layout, 24, torch.device("cpu"))
        self.assertEqual(w, 0.0)
        # Source VLM vision [0:3] cut, prompt text [3:6] kept, style pic [6:10] kept, ref_video latent [10:16] cut, video [16:24] kept
        self.assertFalse(bool(keep[0:3].any()))
        self.assertTrue(bool(keep[3:6].all()))
        self.assertTrue(bool(keep[6:10].all()))
        self.assertFalse(bool(keep[10:16].any()))
        self.assertTrue(bool(keep[16:24].all()))

    def test_strip_sparse_and_source_rf_inversion_completely_removed(self):
        self.assertFalse(hasattr(hs, "strip_sparse"))
        self.assertFalse(hasattr(hs, "run_source_rf_inversion"))
        self.assertFalse(hasattr(hs.SharedConfig(), "strip_sparse_in_shared"))


# ---------------------------------------------------------------------------
# 8. Auto Caption (VLM), Style Tokens, Prompt Builder & Inspector
# ---------------------------------------------------------------------------

class TestAutoCaptionAndStyleTokens(unittest.TestCase):
    def test_vlm_safeguards_focus_presets_and_multiframe_sheet(self):
        for focus in auto_st.CAPTION_FOCUS_MODES:
            inst, pref = auto_st.resolve_caption_focus(focus, custom_instruction="Custom VLM text.")
            self.assertGreater(len(inst), 10)
            self.assertGreater(len(pref), 10)

        # <think> removal + lead-in strip + repetition loop trim
        raw = "<think>internal</think> Style: Bold ink hatching, bold ink hatching, bold ink hatching. Bold ink hatching."
        clean, fb = auto_st.clean_vlm_caption(raw)
        self.assertFalse(fb)
        self.assertNotIn("<think>", clean)
        self.assertTrue(clean.startswith(auto_st.WORLD_PREFIX))

        # Refusal fallback
        clean_ref, fb_ref = auto_st.clean_vlm_caption("I'm sorry, I cannot assist with that.")
        self.assertTrue(fb_ref)
        self.assertIn("handcrafted stylized artwork", clean_ref)

        # Multi-frame 2x2 contact sheet
        vid6 = torch.rand(6, 128, 128, 3)
        sheet = auto_st.prepare_vlm_image(vid6, max_side=256, multi_frame=True)
        self.assertEqual(tuple(sheet.shape), (1, 256, 256, 3))

    def test_tag_safe_ref2va_span_and_inspector(self):
        # Simulate ref_video_1 vision tokens [0:8] + text [8:12], then append style picture tokens [12:28]
        pos_in = [[torch.randn(1, 12, 16), {"minimax_token_tags": torch.tensor([0]*8 + [1]*4)}]]
        style_states = torch.randn(1, 16, 16)
        style_tags = torch.zeros(16, dtype=torch.long)
        merged = st.merge_conditioning(pos_in, style_states, style_tags, placement="after prompt", drop_sink=False)
        span = merged[0][1]["h3_style_token_span"]
        self.assertEqual(span, (12, 28))

        # Subject mask edits ONLY span [12:28], leaving ref_video_1 [0:8] bit-identical
        orig = merged[0][0].clone()
        mask = torch.zeros(8, 8)
        mask[:4, :4] = 1.0
        masked, stats = st.mask_vision_tokens(
            merged[0][0], merged[0][1]["minimax_token_tags"], mask, (4, 4), strength=1.0, return_stats=True, span=span
        )
        self.assertTrue(torch.allclose(masked[:, :8], orig[:, :8], atol=1e-7))
        self.assertFalse(torch.allclose(masked[:, 12:28], orig[:, 12:28], atol=1e-3))
        self.assertIsNotNone(stats)

        # Inspector renders panel cleanly
        before = st.vision_tokens(orig, merged[0][1]["minimax_token_tags"], span=span)
        after = st.vision_tokens(masked, merged[0][1]["minimax_token_tags"], span=span)
        insp = st.make_inspect(torch.rand(1, 128, 128, 3), (4, 4), before, after)
        panel, report = st.render_inspect(insp)
        self.assertEqual(panel.ndim, 4)
        self.assertIn("picture tokens: 16", report)

    def test_prompt_builder_all_modes(self):
        for mode in pr.PROMPT_MODES:
            txt = pr.build_h3_prompt(mode, scene_or_subject="the brass helmet", extra_instructions="Warm rim light.",
                                     style_caption="Hammered copper.", enforce_no_photo=True)
            self.assertIn("Hammered copper.", txt)
            self.assertIn("Warm rim light.", txt)
            if mode.startswith("V2V"):
                self.assertIn("<Video 1>", txt)
            if mode == "H3-Image I2I Restyle":
                self.assertIn("<Picture 1>", txt)


# ---------------------------------------------------------------------------
# 9. All 28 ComfyUI V3 Nodes, Menu Categories, Tooltips, Tools & Legacy Aliases
# ---------------------------------------------------------------------------

class TestNodesAndTools(unittest.TestCase):
    def test_all_28_nodes_schemas_signatures_tooltips_and_categories(self):
        self.assertEqual(len(pkg.NODES), 28)
        cats = {}
        for cls in pkg.NODES:
            sch = cls.define_schema()
            self.assertTrue(sch.node_id.startswith("AshMoTVH3"), f"Expected AshMoTVH3 prefix on {sch.node_id}")
            self.assertTrue(sch.display_name.startswith("AshMoTV H3 "), f"Expected AshMoTV H3 display name on {sch.display_name}")
            self.assertNotIn("026", sch.node_id)
            self.assertNotIn("026", sch.display_name)
            self.assertNotIn("026", sch.category)
            self.assertFalse(sch.is_deprecated)
            for alias in sch.search_aliases:
                self.assertNotIn("026", str(alias))
            cats[sch.category] = cats.get(sch.category, 0) + 1
            sig = inspect.signature(cls.execute)
            params = set(sig.parameters.keys()) - {"cls"}
            inp_ids = {i.id for i in sch.inputs}
            self.assertEqual(inp_ids, params, f"Mismatch on {sch.node_id}")
            for inp in sch.inputs:
                self.assertTrue(bool(inp.tooltip), f"Missing tooltip on {sch.node_id}.{inp.id}")
            for out in sch.outputs:
                self.assertTrue(bool(out.tooltip), f"Missing output tooltip on {sch.node_id}.{out.display_name or out.io_type}")
                self.assertNotIn("026", out.io_type, f"Output type on {sch.node_id} must not contain 026")

        self.assertEqual(cats, {
            "AshMoTV-H3-StyleSuite": 7,
            "AshMoTV-H3-StyleSuite/add-ons": 6,
            "AshMoTV-H3-StyleSuite/advanced-overrides": 6,
            "AshMoTV-H3-StyleSuite/tools": 3,
            "AshMoTV-H3-StyleSuite/experimental": 6,
        })

    def test_legacy_v026_compatibility_aliases_and_slot_interoperability(self):
        import asyncio
        ext = asyncio.run(pkg.comfy_entrypoint())
        node_list = asyncio.run(ext.get_node_list())
        self.assertEqual(len(pkg.LEGACY_NODES), 28)
        self.assertEqual(len(node_list), 56)

        primary_by_id = {c.define_schema().node_id: c for c in pkg.NODES}
        legacy_by_id = {c.define_schema().node_id: c for c in pkg.LEGACY_NODES}
        self.assertEqual(len(legacy_by_id), 28)

        def _types_compatible(out_type, in_type):
            if out_type == "*" or in_type == "*":
                return True
            return bool({t.strip() for t in out_type.split(",")} & {t.strip() for t in in_type.split(",")})

        for primary_cls, legacy_id, legacy_name in pkg.LEGACY_NODE_SPECS:
            self.assertIn(legacy_id, legacy_by_id)
            self.assertTrue(hasattr(pkg, legacy_id), f"Package should expose {legacy_id} attribute")
            p_sch = primary_cls.define_schema()
            l_cls = legacy_by_id[legacy_id]
            l_sch = l_cls.define_schema()

            self.assertEqual(l_sch.node_id, legacy_id)
            self.assertEqual(l_sch.display_name, legacy_name)
            self.assertEqual(l_sch.category, "")
            self.assertTrue(l_sch.is_deprecated)
            self.assertEqual(l_sch.search_aliases, [])

            # Exact positional input order, IDs, types, and options must match 1-to-1 for widgets_values safety
            self.assertEqual([i.id for i in l_sch.inputs], [i.id for i in p_sch.inputs])
            self.assertEqual([i.io_type for i in l_sch.inputs], [i.io_type for i in p_sch.inputs])
            self.assertEqual([i.optional for i in l_sch.inputs], [i.optional for i in p_sch.inputs])

            sig = inspect.signature(l_cls.execute)
            params = set(sig.parameters.keys()) - {"cls"}
            self.assertEqual({i.id for i in l_sch.inputs}, params)

            for p_out, l_out in zip(p_sch.outputs, l_sch.outputs):
                self.assertEqual(p_out.display_name, l_out.display_name)
                self.assertTrue(bool(l_out.tooltip))
                if p_out.io_type == pkg.SA_ADDONS_TYPE:
                    self.assertEqual(l_out.io_type, pkg.SA_ADDONS_LEGACY_TYPE)
                elif p_out.io_type == pkg.ST_ADDONS_TYPE:
                    self.assertEqual(l_out.io_type, pkg.ST_ADDONS_LEGACY_TYPE)
                elif p_out.io_type == pkg.ST_INSPECT_TYPE:
                    self.assertEqual(l_out.io_type, pkg.ST_INSPECT_LEGACY_TYPE)

        # Verify cross-wiring across all 4 directions: old->old, new->new, old->new, new->old
        sa_new_out = pkg.AshMoTVH3SAHeadProfile.define_schema().outputs[0].io_type
        sa_old_out = pkg.H3SAHeadProfileV026.define_schema().outputs[0].io_type
        sa_new_in = [i for i in pkg.AshMoTVH3SharedAttentionAdvanced.define_schema().inputs if i.id == "addons"][0].io_type
        sa_old_in = [i for i in pkg.H3SharedAttentionAdvancedV026.define_schema().inputs if i.id == "addons"][0].io_type
        for out_t in (sa_new_out, sa_old_out):
            for in_t in (sa_new_in, sa_old_in):
                self.assertTrue(_types_compatible(out_t, in_t), f"Incompatible {out_t} -> {in_t}")

        st_new_out = pkg.AshMoTVH3STSubjectRemoval.define_schema().outputs[0].io_type
        st_old_out = pkg.H3STSubjectRemovalV026.define_schema().outputs[0].io_type
        st_new_in = [i for i in pkg.AshMoTVH3StyleTokensSimple.define_schema().inputs if i.id == "addons"][0].io_type
        st_old_in = [i for i in pkg.H3StyleTokensSimpleV026.define_schema().inputs if i.id == "addons"][0].io_type
        for out_t in (st_new_out, st_old_out):
            for in_t in (st_new_in, st_old_in):
                self.assertTrue(_types_compatible(out_t, in_t), f"Incompatible {out_t} -> {in_t}")

        insp_new_out = pkg.AshMoTVH3StyleTokensSimple.define_schema().outputs[2].io_type
        insp_old_out = pkg.H3StyleTokensSimpleV026.define_schema().outputs[2].io_type
        insp_new_in = pkg.AshMoTVH3StyleTokensInspector.define_schema().inputs[0].io_type
        insp_old_in = pkg.H3StyleTokensInspectorV026.define_schema().inputs[0].io_type
        for out_t in (insp_new_out, insp_old_out):
            for in_t in (insp_new_in, insp_old_in):
                self.assertTrue(_types_compatible(out_t, in_t), f"Incompatible {out_t} -> {in_t}")

        # Verify legacy node execution works identically
        old_prompt = pkg.H3PromptBuilderV026.execute("H3-Image T2I Style", "a bronze statue", "", True)[0]
        new_prompt = pkg.AshMoTVH3PromptBuilder.execute("H3-Image T2I Style", "a bronze statue", "", True)[0]
        self.assertEqual(old_prompt, new_prompt)

    def test_v2v_restyle_sliders_always_honored_and_no_duplicate_advanced_inputs(self):
        # Every slider on AshMoTVH3SAV2VRestyle must pass through directly (no silent preset override)
        out = pkg.AshMoTVH3SAV2VRestyle.execute(0.37, 0.12, "10-49", 0.55, 0.15, True, False)[0]
        self.assertAlmostEqual(out["cfg"]["ref_video_end_percent"], 0.37)
        self.assertAlmostEqual(out["cfg"]["ref_video_fade"], 0.12)
        self.assertEqual(out["cfg"]["ref_video_blocks"], "10-49")
        self.assertAlmostEqual(out["cfg"]["preserve_motion"], 0.55)
        self.assertAlmostEqual(out["cfg"]["preserve_motion_end"], 0.15)
        self.assertTrue(out["cfg"]["cut_ref_images"])
        self.assertFalse(out["cfg"]["cut_ref_video_vision"])

        # Simple must expose `blocks`, and Advanced must NOT duplicate V2V/I2I add-on sliders
        simple_ids = {i.id for i in pkg.AshMoTVH3SharedAttentionSimple.define_schema().inputs}
        adv_ids = {i.id for i in pkg.AshMoTVH3SharedAttentionAdvanced.define_schema().inputs}
        self.assertIn("blocks", simple_ids)
        for dup in ("preserve_motion", "preserve_motion_end", "ref_video_end_percent",
                    "ref_video_fade", "ref_video_blocks", "cut_ref_images", "cut_ref_video_vision"):
            self.assertNotIn(dup, adv_ids, f"Duplicate V2V input {dup} found on Advanced node")

    def test_multiframe_style_image_requires_animated_ref_addon(self):
        class _CountingVAE:
            def __init__(self):
                self.last_t = None
            def encode(self, imgs):
                self.last_t = int(imgs.shape[0])
                return torch.zeros(1, 4, max(1, (self.last_t - 1) // 4 + 1), imgs.shape[1] // 8, imgs.shape[2] // 8)

        batch6 = torch.rand(6, 64, 64, 3)
        dm = FakeDM(n_blocks=2, is_image=False, pos_dims=3)
        mp1 = FakePatcher(dm)
        vae1 = _CountingVAE()
        pkg.AshMoTVH3SharedAttentionSimple.execute(
            mp1, vae1, batch6, 0, 0, "keep aspect", 0.2, 0.25, 0.0, 0.1, 1.4, 1.6, 0.75, "0-999", 0.05
        )
        self.assertEqual(vae1.last_t, 1, "Without Animated Reference add-on, only frame 0 should be encoded")

        mp2 = FakePatcher(dm)
        vae2 = _CountingVAE()
        anim_addon = pkg.AshMoTVH3SAAnimatedRef.execute("cycle", 1.0, 0, 16)[0]
        pkg.AshMoTVH3SharedAttentionSimple.execute(
            mp2, vae2, batch6, 0, 0, "keep aspect", 0.2, 0.25, 0.0, 0.1, 1.4, 1.6, 0.75, "0-999", 0.05,
            addons=anim_addon,
        )
        self.assertEqual(vae2.last_t, 6, "With Animated Reference add-on, all frames up to max_ref_frames should be encoded")

    def test_frame_hold_and_style_swatch(self):
        frames = torch.arange(9).float().view(9, 1, 1, 1).expand(9, 8, 8, 3)
        f2 = pkg.AshMoTVH3FrameHold.execute(frames, hold_every=2, start_offset=0)[0]
        self.assertEqual(f2.shape, frames.shape)
        self.assertEqual(f2[:, 0, 0, 0].tolist(), [0, 0, 2, 2, 4, 4, 6, 6, 8])

        swatch = pkg.AshMoTVH3StyleSwatch.execute(
            torch.rand(1, 128, 128, 3), 64, 0.25, 128, 128, 0.25, True, True, 3, 0
        )[0]
        self.assertEqual(tuple(swatch.shape), (1, 128, 128, 3))

    def test_banned_legacy_symbols_absent_from_package(self):
        with open(os.path.join(ROOT, "__init__.py"), "r", encoding="utf-8") as f:
            txt = f.read()
        for sym in ("strip_sparse_in_shared", "skip_first_frame", "joint_prompt",
                    "joint_pointer", "H3SourceRFInversion", "H3STAutoMediumTag"):
            self.assertNotIn(sym, txt)


    def test_bundled_workflows_are_valid(self):
        import json
        wf_dir = os.path.join(ROOT, "workflows")
        expected_api = {
            "00_auto_style_director_v2v.json",
            "00b_auto_style_director_t2v.json",
            "01_t2v_style.json",
            "02_v2v_restyle.json",
            "03_v2v_vfx_masked_reskin.json",
            "04_v2v_animated_stopmotion.json",
            "05_v2v_anti_reference.json",
            "06_t2v_content_head_identity_lock.json",
            "07_h3_image_t2i_style.json",
            "08_h3_image_i2i_restyle.json",
            "09_v2v_styleidpp_pdr_acr.json",
        }
        expected_ui = {
            "AshMoTV_Style stream_H3 T2V.json",
            "AshMoTV_h3_image_t2i_style.json",
        }
        found = set(os.listdir(wf_dir))
        self.assertEqual(found, expected_api | expected_ui)
        schemas = {n.define_schema().node_id: n.define_schema() for n in pkg.NODES}

        for fn in sorted(expected_api):
            with open(os.path.join(wf_dir, fn), "r", encoding="utf-8") as f:
                raw = f.read()
            self.assertNotIn("026", raw, f"{fn}: must not reference 026")
            wf = json.loads(raw)
            self.assertNotIn("nodes", wf, f"{fn}: expected API format")
            for nid, nd in wf.items():
                self.assertTrue(nd.get("_meta", {}).get("title"), f"{fn}:{nid} has no title")
                ct = nd["class_type"]
                self.assertFalse(ct.endswith(("V022", "V023", "V024", "V025", "V026")), f"{fn}:{nid} uses outdated node {ct}")
                if ct.startswith("AshMoTVH3"):
                    self.assertIn(ct, schemas, f"{fn}: unknown node {ct}")
                    sch = schemas[ct]
                    in_map = {i.id: i for i in sch.inputs}
                    for k, val in nd["inputs"].items():
                        self.assertIn(k, in_map, f"{fn}:{nid} {ct} has no input {k}")
                        inp = in_map[k]
                        if inp.io_type == "COMBO" and isinstance(val, str):
                            opts = inp.kw.get("options") or []
                            if opts:
                                self.assertIn(val, opts, f"{fn}:{nid} {ct}.{k}={val!r} not in {opts}")
                    for inp in sch.inputs:
                        if not inp.optional:
                            self.assertIn(inp.id, nd["inputs"], f"{fn}:{nid} {ct} missing required input {inp.id}")
                if ct == "MiniMaxH3ReferenceToVideo":
                    self.assertNotIn("ref_video_0", nd["inputs"], f"{fn}: must use ref_videos.ref_video_0")
                    if fn.startswith(("00_", "02_", "03_", "04_", "05_", "09_")):
                        self.assertIn("ref_videos.ref_video_0", nd["inputs"], f"{fn}: missing ref_videos.ref_video_0 link")
                if ct == "MiniMaxH3ImageConditioning":
                    self.assertNotIn("image_1", nd["inputs"], f"{fn}: must use images.image_0")
                    if fn.startswith("08_"):
                        self.assertIn("images.image_0", nd["inputs"], f"{fn}: missing images.image_0 link")
                if ct == "VAEDecodeAudio":
                    self.assertNotIn("audio_vae", nd["inputs"], f"{fn}: VAEDecodeAudio must use 'vae', not 'audio_vae'")
                    self.assertIn("vae", nd["inputs"], f"{fn}: VAEDecodeAudio missing 'vae'")
                if ct == "ModelAttentionBackend":
                    self.assertNotIn("backend", nd["inputs"], f"{fn}: ModelAttentionBackend must use 'attention', not 'backend'")
                    self.assertEqual(nd["inputs"].get("attention"), "comfy kitchen attention", f"{fn}: missing comfy kitchen attention")
                for k, v in nd["inputs"].items():
                    if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                        self.assertIn(v[0], wf, f"{fn}:{nid}.{k} links to missing node {v[0]}")

        widget_types = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}
        for fn in sorted(expected_ui):
            with open(os.path.join(wf_dir, fn), "r", encoding="utf-8") as f:
                wf = json.load(f)
            self.assertIn("nodes", wf, f"{fn}: expected UI format")
            nodes_by_id = {n["id"]: n for n in wf["nodes"]}
            suite_nodes = [n for n in wf["nodes"] if n.get("type", "").startswith(("AshMoTVH3", "H3"))]
            self.assertTrue(suite_nodes, f"{fn}: expected AshMoTVH3 suite nodes")
            for n in suite_nodes:
                nt = n["type"]
                self.assertFalse(nt.endswith(("V022", "V023", "V024", "V025", "V026")), f"{fn}: outdated node {nt}")
                self.assertIn(nt, schemas, f"{fn}: unknown node {nt}")
                sch = schemas[nt]
                sch_widgets = [i for i in sch.inputs if i.io_type in widget_types and not i.kw.get("force_input", False)]
                wv = n.get("widgets_values") or []
                self.assertEqual(len(wv), len(sch_widgets), f"{fn}: node {n['id']} ({nt}) widget count mismatch")
                wvn = n.get("widgets_values_named") or {}
                for inp, val in zip(sch_widgets, wv):
                    if inp.id in wvn:
                        self.assertEqual(wvn[inp.id], val, f"{fn}: node {n['id']} ({nt}).{inp.id} mismatch")
                    if inp.io_type == "BOOLEAN":
                        self.assertIsInstance(val, bool, f"{fn}: node {n['id']} ({nt}).{inp.id} expected bool, got {val!r}")
                    if inp.io_type == "COMBO" and isinstance(val, str):
                        opts = inp.kw.get("options") or []
                        if opts:
                            self.assertIn(val, opts, f"{fn}: node {n['id']} ({nt}).{inp.id}={val!r} not in {opts}")
            for link in wf.get("links") or []:
                _, src_id, src_slot, dst_id, dst_slot, _ = link
                if src_id in nodes_by_id and dst_id in nodes_by_id:
                    st_type = nodes_by_id[src_id].get("type", "")
                    dt_type = nodes_by_id[dst_id].get("type", "")
                    if st_type in schemas and dt_type in schemas:
                        out_t = schemas[st_type].outputs[src_slot].io_type
                        dst_in_name = nodes_by_id[dst_id]["inputs"][dst_slot]["name"]
                        in_t = next(i.io_type for i in schemas[dt_type].inputs if i.id == dst_in_name)
                        self.assertTrue(bool({t.strip() for t in out_t.split(",")} & {t.strip() for t in in_t.split(",")}))



# ---------------------------------------------------------------------------
# 10. StyleID++ (PDR Injection-Only RoPE Removal + Head-Chunked Spatial/Temporal ACR)
# ---------------------------------------------------------------------------

class TestStyleIDPlusPlus(unittest.TestCase):
    def test_pdr_achieves_zero_permutation_equivariance_error_vs_native_rope(self):
        """Reproduces StyleID++ Fig. 3 / Table 1: swapping halves of style K/V changes RoPE output
        (PEE > 0) while PDR (pre-RoPE cross-image Q/K) has PEE == 0 and bit-identical output."""
        torch.manual_seed(25)
        nc, ns, h, d = 16, 16, 4, 8
        qn_vid = torch.randn(nc, h, d)
        kn_ref = torch.randn(ns, h, d)
        v_ref = torch.randn(ns, h, d)
        # Distinct RoPE tables for content & style coordinates
        freqs_c = torch.linspace(0.0, 2.0, nc).unsqueeze(1).expand(nc, d // 2)
        freqs_s = torch.linspace(0.0, 2.0, ns).unsqueeze(1).expand(ns, d // 2)
        tb_c = sys.modules["comfy.ldm.minimax.model"].rope_rotation_table(freqs_c, torch.float32)
        tb_s = sys.modules["comfy.ldm.minimax.model"].rope_rotation_table(freqs_s, torch.float32)

        # Top/bottom half swap permutation on the style tokens
        perm = torch.cat([torch.arange(ns // 2, ns), torch.arange(0, ns // 2)])

        def _attn_probs(q_t, k_t):
            logits = torch.einsum("nhd,mhd->hnm", q_t, k_t) / math.sqrt(d)
            return torch.softmax(logits, dim=-1)

        # 1. Native RoPE injection: swapping style tokens before applying style-grid RoPE -> large PEE!
        q_rot = hs.apply_partial_rope(qn_vid, tb_c, d)
        k_rot_orig = hs.apply_partial_rope(kn_ref, tb_s, d)
        k_rot_swap = hs.apply_partial_rope(kn_ref[perm], tb_s, d)
        pee_native = hs.permutation_equivariance_error(
            _attn_probs(q_rot, k_rot_orig), _attn_probs(q_rot, k_rot_swap), perm
        )
        self.assertGreater(pee_native, 0.05, "Native RoPE should exhibit strong cross-image positional leakage")

        # 2. StyleID++ PDR (pre-RoPE Q/K): exact PEE == 0.0 and identical retrieved output!
        a_pdr_orig = _attn_probs(qn_vid, kn_ref)
        a_pdr_swap = _attn_probs(qn_vid, kn_ref[perm])
        pee_pdr = hs.permutation_equivariance_error(a_pdr_orig, a_pdr_swap, perm)
        self.assertLess(pee_pdr, 1e-6)

        # 3. StyleID++ PDR + ACR also has exact PEE == 0.0 and identical output under style permutation!
        k_c_rot = hs.apply_partial_rope(torch.randn(nc, h, d), tb_c, d)
        out_orig, a_acr_orig = hs.acr_attention_frame(
            q_rot, k_c_rot, qn_vid, kn_ref, v_ref,
            kappa_q=4, kappa_s=6, lambda_self=0.25, lambda_aff=0.25, head_chunk=2, return_attn=True,
        )
        out_swap, a_acr_swap = hs.acr_attention_frame(
            q_rot, k_c_rot, qn_vid, kn_ref[perm], v_ref[perm],
            kappa_q=4, kappa_s=6, lambda_self=0.25, lambda_aff=0.25, head_chunk=2, return_attn=True,
        )
        pee_acr = hs.permutation_equivariance_error(a_acr_orig, a_acr_swap, perm)
        self.assertLess(pee_acr, 1e-6)
        self.assertTrue(torch.allclose(out_orig, out_swap, atol=1e-5))

    def test_acr_head_chunk_invariance_and_subject_mask_sigma_safety(self):
        """Chunking heads (1, 2, 4) must be bit-identical, and -10000 subject_mask must stay zero weight
        without inflating row std sigma_i."""
        torch.manual_seed(26)
        nc, ns, h, d = 12, 16, 4, 8
        qc, kc = torch.randn(nc, h, d), torch.randn(nc, h, d)
        qs, kr, vr = torch.randn(nc, h, d), torch.randn(ns, h, d), torch.randn(ns, h, d)
        mask_bias = torch.zeros(1, ns)
        mask_bias[:, :6] = -10000.0  # mask out first 6 style keys

        o1, a1 = hs.acr_attention_frame(qc, kc, qs, kr, vr, kappa_q=4, kappa_s=6,
                                        lambda_self=0.2, lambda_aff=0.2, ref_mask_bias=mask_bias,
                                        head_chunk=1, return_attn=True)
        o2, _ = hs.acr_attention_frame(qc, kc, qs, kr, vr, kappa_q=4, kappa_s=6,
                                       lambda_self=0.2, lambda_aff=0.2, ref_mask_bias=mask_bias,
                                       head_chunk=2, return_attn=True)
        o4, _ = hs.acr_attention_frame(qc, kc, qs, kr, vr, kappa_q=4, kappa_s=6,
                                       lambda_self=0.2, lambda_aff=0.2, ref_mask_bias=mask_bias,
                                       head_chunk=4, return_attn=True)
        self.assertTrue(torch.allclose(o1, o2, atol=1e-6))
        self.assertTrue(torch.allclose(o1, o4, atol=1e-6))
        self.assertTrue(torch.isfinite(o1).all())
        # Masked style keys must receive strictly zero attention weight
        self.assertLess(float(a1[:, :, :6].abs().max()), 1e-6)

    def test_acr_neighbor_affinity_promotes_shared_style_mode(self):
        """When content token 0 attends strongly to content token 1, token 1's dominant style peak
        must enter token 0's candidate set and gain probability mass when lambda_aff > 0."""
        nc, ns, h, d = 4, 8, 2, 8
        # Make content token 0 strongly attend to content token 1 (identical large content vector)
        qc = torch.zeros(nc, h, d)
        kc = torch.zeros(nc, h, d)
        qc[0, :, 0] = 5.0
        kc[1, :, 0] = 5.0
        kc[0, :, 1] = 1.0  # self weaker than neighbor 1

        # Make style key 7 clearly dominant for token 1, while token 0 has a near-tie between keys 0..7
        qs = torch.zeros(nc, h, d)
        kr = torch.zeros(ns, h, d)
        qs[0, :, 0] = 0.5
        kr[0, :, 0] = 0.6   # slight lead for key 0 on token 0
        kr[7, :, 0] = 0.5   # close runner-up for token 0
        qs[1, :, 2] = 6.0
        kr[7, :, 2] = 6.0   # key 7 is overwhelmingly dominant for neighbor token 1
        kr[1:7, :, 3] = 0.1
        vr = torch.eye(ns, d).unsqueeze(1).expand(ns, h, d).clone()

        _, a_no_aff = hs.acr_attention_frame(qc, kc, qs, kr, vr, kappa_q=1, kappa_s=2,
                                             lambda_self=0.2, lambda_aff=0.0, head_chunk=2, return_attn=True)
        _, a_with_aff = hs.acr_attention_frame(qc, kc, qs, kr, vr, kappa_q=1, kappa_s=2,
                                               lambda_self=0.2, lambda_aff=1.0, head_chunk=2, return_attn=True)
        self.assertGreater(float(a_with_aff[:, 0, 7].mean()), float(a_no_aff[:, 0, 7].mean()))

    def test_styleidpp_pdr_and_temporal_acr_full_video_and_image_forward(self):
        """End-to-end forward pass through FakeDM for Video (with temporal ACR) and H3-Image (2D pos_ids)."""
        torch.manual_seed(27)
        with torch.no_grad():
            # 1. Multi-frame video with PDR + temporal ACR + animated ref + target mask
            dm_v = FakeDM(n_blocks=3, is_image=False, pos_dims=3)
            mp_v = FakePatcher(dm_v)
            ref_v = torch.randn(1, 4, 1, 4, 4)
            x_v = torch.randn(1, 4, 3, 4, 4)
            x_a = torch.randn(1, 8, 2, 2)
            ctx = torch.randn(1, 4, 32)
            cfg_v = hs.SharedConfig(
                share_mode="fixed", ref_share_start=0.35, ref_share_end=0.35,
                pdr_no_rope=True, acr_enabled=True, acr_kappa_q=4, acr_kappa_s=6,
                acr_lambda_self=0.2, acr_lambda_aff=0.2, acr_blocks=frozenset({1, 2}),
                acr_temporal_neighbors=True, acr_head_chunk=2,
            )
            st_v, _ = hs.register(mp_v, cfg_v, ref_v)
            out_v = st_v.apply_model_wrapper(
                FakeExecutor(mp_v.model), [x_v, x_a], torch.tensor([0.5]), None, ctx, None, _make_opts(mp_v, 0.5)
            )
            self.assertEqual(out_v[0].shape, x_v.shape)
            self.assertTrue(torch.isfinite(out_v[0]).all())
            self.assertIn("styleidpp_pdr", st_v.logged)
            self.assertIn("styleidpp_acr", st_v.logged)

            # 2. H3-Image (4D, 2D pos_ids) with PDR + ACR
            dm_i = FakeDM(n_blocks=2, is_image=True, pos_dims=2)
            mp_i = FakePatcher(dm_i)
            ref_i = torch.randn(1, 4, 1, 4, 4)
            x_i = torch.randn(1, 4, 4, 4)
            cfg_i = hs.SharedConfig(
                share_mode="fixed", ref_share_start=0.30, ref_share_end=0.30,
                pdr_no_rope=True, acr_enabled=True, acr_kappa_q=4, acr_kappa_s=6,
                acr_temporal_neighbors=False, acr_head_chunk=2,
            )
            st_i, _ = hs.register(mp_i, cfg_i, ref_i, is_image_model=True)
            out_i = st_i.apply_model_wrapper(
                FakeExecutor(mp_i.model), x_i, torch.tensor([0.5]), None, ctx, None, _make_opts(mp_i, 0.5)
            )
            self.assertEqual(out_i.shape, x_i.shape)
            self.assertTrue(torch.isfinite(out_i).all())

    def test_styleidpp_addon_node_execution_and_resolve_fields(self):
        addon = pkg.AshMoTVH3SAStyleIDPlusPlus.execute(True, True, 24, 48, 0.25, 0.15, "15-42", 0.9, True, 4)[0]
        fields, _ = pkg.resolve_fields({}, addon)
        self.assertTrue(fields["pdr_no_rope"])
        self.assertTrue(fields["acr_enabled"])
        self.assertEqual(fields["acr_kappa_q"], 24)
        self.assertEqual(fields["acr_kappa_s"], 48)
        self.assertAlmostEqual(fields["acr_lambda_self"], 0.25)
        self.assertAlmostEqual(fields["acr_lambda_aff"], 0.15)
        self.assertEqual(fields["acr_blocks"], frozenset(range(15, 43)))
        self.assertAlmostEqual(fields["acr_end_percent"], 0.9)
        self.assertTrue(fields["acr_temporal_neighbors"])
        self.assertEqual(fields["acr_head_chunk"], 4)



# ---------------------------------------------------------------------------
# 11. H3 Auto Style Director (v0.26.1: VLM 4-Regime, Continuous Math, start_percent override & H3-Image guard)
# ---------------------------------------------------------------------------

class _FakeVLMClip:
    def __init__(self, reply_text):
        self.reply_text = reply_text
        self.calls = 0

    def tokenize(self, text, images=None, min_length=1, thinking=False):
        self.calls += 1
        return {"prompt": text, "n_img": len(images or [])}

    def generate(self, tokens, do_sample=False, max_length=192, repetition_penalty=1.1, seed=0):
        return [self.reply_text]

    def decode(self, gen_out, skip_special_tokens=True):
        return gen_out[0]


class TestAutoStyleDirector(unittest.TestCase):
    def _make_dark_void_linework(self):
        img = torch.zeros(1, 512, 768, 3)
        for y in range(120, 400, 8):
            img[:, y, 200:680:4, :] = 0.95
        for x in range(200, 680, 12):
            img[:, 120:400:4, x, :] = 0.85
        return img

    def _make_bokeh_craft(self):
        torch.manual_seed(99)
        h, w = 256, 256
        ys = torch.linspace(-1.0, 1.0, h).view(h, 1, 1)
        xs = torch.linspace(-1.0, 1.0, w).view(1, w, 1)
        bg = torch.cat([
            0.5 + 0.45 * torch.sin(3.0 * xs + 2.0 * ys),
            0.4 + 0.40 * torch.cos(2.5 * xs - 3.0 * ys),
            0.25 + 0.25 * torch.sin(4.0 * ys + 0.5 * xs),
        ], dim=-1).clamp(0.0, 1.0)
        fg = bg.clone()
        tex = torch.rand(144, 128, 3) * 0.65 + 0.15
        tex[..., 2] = (tex[..., 2] + 0.35).clamp(0.0, 1.0)
        fg[56:200, 64:192] = tex
        return fg.unsqueeze(0)

    def _make_painterly(self):
        h, w = 256, 256
        ys = torch.linspace(0.0, 1.0, h).view(h, 1, 1)
        xs = torch.linspace(0.0, 1.0, w).view(1, w, 1)
        img = torch.cat([
            0.35 + 0.35 * xs + 0.15 * torch.sin(10.0 * ys),
            0.30 + 0.30 * ys + 0.10 * torch.cos(8.0 * xs),
            0.45 + 0.25 * (1.0 - xs) + 0.10 * torch.sin(7.0 * (xs + ys)),
        ], dim=-1).clamp(0.0, 1.0)
        return img.unsqueeze(0)

    def test_vlm_structured_parser_and_zero_shot_3d_craft_embroidery(self):
        # 1. Clean 4-line VLM output with <think> block for macro embroidery on linen
        raw = (
            "<think>This is thread embroidery on burlap fabric.</think>\n"
            "REGIME: 3d_craft\n"
            "CLUTTERED_BG: no\n"
            "TINY_DETAIL: no\n"
            "CAPTION: Tactile hand-stitched satin-stitch wool embroidery on coarse warm beige woven linen with soft raking studio light."
        )
        vlm = _FakeVLMClip(raw)
        oversized_emb = torch.rand(1, 896, 1600, 3) * 0.5 + 0.25
        plan = ad.build_director_plan(oversized_emb, task="V2V Full Restyle", vlm_clip=vlm)
        self.assertEqual(vlm.calls, 1)
        self.assertEqual(plan["style_stats"]["regime"], "3d_craft")
        self.assertEqual(plan["style_stats"]["regime_source"], "VLM")
        # Unconditional resize cap <= 768px (divisible by 32)
        self.assertEqual(plan["style_image"].shape[2], 768)
        self.assertEqual(plan["style_image"].shape[1], 416)
        self.assertTrue(plan["sa_addons"]["cfg"]["pdr_no_rope"])
        self.assertFalse(plan["sa_addons"]["cfg"]["acr_enabled"])
        self.assertAlmostEqual(plan["sa_addons"]["cfg"]["ref_sigma_scale"], 0.65)
        self.assertAlmostEqual(plan["sa_addons"]["cfg"]["v_shuffle"], 0.35)
        self.assertAlmostEqual(plan["sa_addons"]["cfg"]["preserve_luma"], 0.55)
        self.assertNotIn("subject_mask", plan["sa_addons"]["obj"])  # CLUTTERED_BG=no
        self.assertIn("handcrafted tactile physical material", plan["prompt"])
        self.assertNotIn("REGIME:", plan["st_addons"]["cfg"]["auto_caption"])

        # 2. Bokeh craft figurine with CLUTTERED_BG: yes triggers auto bokeh-BG mask
        vlm_bokeh = _FakeVLMClip(
            "REGIME: 3d_craft\nCLUTTERED_BG: yes\nTINY_DETAIL: no\n"
            "CAPTION: Needle-felted wool and aged parchment craft texture with stitched seams."
        )
        pb = ad.build_director_plan(self._make_bokeh_craft(), task="V2V Full Restyle", vlm_clip=vlm_bokeh)
        self.assertIn("subject_mask", pb["sa_addons"]["obj"])
        self.assertIn("subject_mask", pb["st_addons"]["obj"])

        # 3. Malformed / prose-only VLM response never leaks headers and still classifies cleanly
        p_prose = auto_st.parse_vlm_director_output("Loose wet-on-wet watercolor wash with soft pastel blooms.")
        self.assertEqual(p_prose["regime"], "2d_art")
        self.assertFalse(p_prose["parsed_ok"])
        self.assertFalse(p_prose["used_fallback"])
        self.assertIn("watercolor", p_prose["caption"])

    def test_attention_modes_continuous_preserve_luma_and_source_video(self):
        # Continuous preserve_luma: mid-key -> 0.48, pure white -> 0.0, pitch black -> 0.0
        self.assertAlmostEqual(ad.continuous_preserve_luma(0.10, base_luma=0.48), 0.48)
        self.assertAlmostEqual(ad.continuous_preserve_luma(0.85, base_luma=0.48), 0.0)
        mid_val = ad.continuous_preserve_luma(0.425, base_luma=0.48)
        self.assertTrue(0.15 < mid_val < 0.35)

        # Painterly without VLM defaults safely to 2d_art -> untwisting_rope in auto mode
        paint = self._make_painterly()
        p_auto = ad.build_director_plan(paint, task="V2V Full Restyle", attention_mode="auto (best per style)")
        self.assertEqual(p_auto["style_stats"]["regime"], "2d_art")
        self.assertFalse(p_auto["sa_addons"]["cfg"]["pdr_no_rope"])
        self.assertAlmostEqual(p_auto["sa_addons"]["cfg"]["ref_sigma_scale"], 0.70)

        p_pdr = ad.build_director_plan(paint, task="V2V Full Restyle", attention_mode="pdr (StyleID++)")
        self.assertTrue(p_pdr["sa_addons"]["cfg"]["pdr_no_rope"])
        self.assertAlmostEqual(p_pdr["sa_addons"]["cfg"]["ref_sigma_scale"], 0.48)

        # Dark void linework fallback -> linework + tiny_detail zoom-crop; forced untwisting_rope lifts high/nope
        cal = self._make_dark_void_linework()
        c_auto = ad.build_director_plan(cal, task="V2V Full Restyle", attention_mode="auto (best per style)")
        self.assertEqual(c_auto["style_stats"]["regime"], "linework")
        self.assertTrue(c_auto["sa_addons"]["cfg"]["pdr_no_rope"])
        self.assertFalse(c_auto["sa_addons"]["cfg"]["acr_enabled"])
        self.assertEqual(c_auto["sa_addons"]["cfg"]["preserve_luma"], 0.0)
        self.assertLess(c_auto["style_image"].shape[2], cal.shape[2])

        c_rope = ad.build_director_plan(cal, task="V2V Full Restyle", attention_mode="untwisting_rope")
        self.assertFalse(c_rope["sa_addons"]["cfg"]["pdr_no_rope"])
        self.assertAlmostEqual(c_rope["sa_addons"]["cfg"]["high_scale_start"], 0.15)
        self.assertAlmostEqual(c_rope["sa_addons"]["cfg"]["nope_scale"], 1.55)

        # Green-screen high-motion dark-subject source video
        src_vid = torch.zeros(45, 360, 640, 3)
        src_vid[..., 1] = 0.72
        for t in range(45):
            x0 = 20 + (t * 28) % 340
            src_vid[t, 40:330, x0:x0 + 220, :] = torch.tensor([0.10, 0.10, 0.12])
        pv = ad.build_director_plan(cal, task="V2V Full Restyle", source_video=src_vid, max_side=832)
        self.assertEqual(pv["width"], 640)
        self.assertEqual(pv["height"], 352)
        self.assertEqual(pv["length"], 39)
        self.assertTrue(pv["source_stats"]["flat_or_chroma_bg"])
        self.assertTrue(pv["source_stats"]["high_motion"])
        self.assertTrue(pv["source_stats"]["dark_subject"])
        self.assertEqual(pv["sa_addons"]["cfg"]["ref_video_blocks"], "12-49")
        self.assertIn("bright white contour", pv["prompt"])

    def test_start_percent_user_override_step_gating_and_h3_image_head_guard(self):
        # 1. User changing start_percent on H3 Shared Attention MUST override Auto Style Director!
        paint = self._make_painterly()
        plan = ad.build_director_plan(paint, task="V2V Full Restyle", source_lock=0.80)
        self.assertAlmostEqual(plan["sa_addons"]["cfg"]["start_percent"], 0.122, places=3)

        # Untouched SA default (0.05) inherits Auto Director (0.122)
        f_def, _ = pkg.resolve_fields({"start_percent": 0.05, "ref_sigma_scale": 0.75}, plan["sa_addons"])
        self.assertAlmostEqual(f_def["start_percent"], 0.122, places=3)

        # User edits start_percent to 0.40 on H3 Shared Attention -> user wins over Auto Director!
        f_usr, _ = pkg.resolve_fields({"start_percent": 0.40, "ref_sigma_scale": 0.35}, plan["sa_addons"])
        self.assertAlmostEqual(f_usr["start_percent"], 0.40, places=5)
        self.assertAlmostEqual(f_usr["ref_sigma_scale"], 0.35, places=5)

        # User edits start_percent to 0.00 (differs from default 0.05) -> user wins!
        f_zero, _ = pkg.resolve_fields({"start_percent": 0.0}, plan["sa_addons"])
        self.assertAlmostEqual(f_zero["start_percent"], 0.0, places=5)

        # 2. Verify start_percent actually disables Shared Attention on early steps in FakeDM!
        torch.manual_seed(41)
        with torch.no_grad():
            dm = FakeDM(n_blocks=2, is_image=False, pos_dims=3)
            mp = FakePatcher(dm)
            ref_lat = torch.randn(1, 4, 1, 4, 4)
            x_vid = torch.randn(1, 4, 2, 4, 4)
            x_aud = torch.randn(1, 8, 2, 2)
            ctx = torch.randn(1, 4, 32)
            cfg = hs.SharedConfig(share_mode="fixed", ref_share_start=0.5, ref_share_end=0.5, start_percent=0.50)
            st_obj, _ = hs.register(mp, cfg, ref_lat)
            # Early step (sigma=0.9 -> progress=0.1 < 0.50): MUST skip bank capture & stay inactive
            st_obj.apply_model_wrapper(FakeExecutor(mp.model), [x_vid, x_aud], torch.tensor([0.9]), None, ctx, None,
                                       _make_opts(mp, 0.9))
            self.assertFalse(st_obj.active)
            self.assertEqual(len(st_obj.bank), 0)
            self.assertIn("start_pct_skip", st_obj.logged)
            # Late step (sigma=0.3 -> progress=0.7 >= 0.50): MUST activate & bank
            st_obj.apply_model_wrapper(FakeExecutor(mp.model), [x_vid, x_aud], torch.tensor([0.3]), None, ctx, None,
                                       _make_opts(mp, 0.3))
            self.assertTrue(st_obj.active)
            self.assertGreater(len(st_obj.bank), 0)
            self.assertIn("start_pct_on", st_obj.logged)

        # 3. step_progress fallback when sample_sigmas is None (rectified-flow 1 - sigma)
        self.assertAlmostEqual(hs.step_progress(0.8, None), 0.2, places=5)
        self.assertAlmostEqual(hs.step_progress(0.2, None), 0.8, places=5)

        # 4. H3-Image T2I uses end_percent=0.65 (clean 6-step PDD), triangle AdaIN, and attaches shared H3 Head Profile
        p_img = ad.build_director_plan(paint, task="H3-Image T2I Style")
        self.assertAlmostEqual(p_img["sa_addons"]["cfg"]["end_percent"], 0.65)
        self.assertEqual(p_img["sa_addons"]["cfg"]["output_adain_schedule"], "triangle")
        self.assertIn("head", p_img["sa_addons"]["obj"])
        self.assertEqual(p_img["sa_addons"]["obj"]["head"]["profile"], "h3_probe_avg.json")

        # 5. Video T2V DOES attach h3_probe_avg.json & node execution resolves cleanly
        res = pkg.AshMoTVH3AutoStyleDirector.execute(
            paint, "T2V Stylized Scene", 0.70, 0.55, "3d_craft", "untwisting_rope",
            "a sailboat on calm water", 832, ad.STYLE_MASK_MODES[0], True, True,
        )
        sa_addons, st_addons, prepped_img, prompt, width, height, length, report = res
        fields, obj = pkg.resolve_fields({}, sa_addons)
        cfg2 = hs.SharedConfig(**fields)
        self.assertFalse(cfg2.pdr_no_rope)
        self.assertIn("head", obj)
        self.assertEqual(obj["head"]["profile"], "h3_probe_avg.json")
        self.assertAlmostEqual(cfg2.v_shuffle, 0.35)
        self.assertEqual(width, 832)
        self.assertEqual(height, 480)
        self.assertEqual(length, 39)
        self.assertIn("manual override", report)

        # 6. Anti-Leak mask_mode keep_masked_only inversion
        fg_mask = torch.zeros(1, 64, 64)
        fg_mask[:, 16:48, 16:48] = 1.0
        al_keep = pkg.AshMoTVH3SAAntiLeak.execute(0.2, 0.6, 1.1, 1.0, "keep_masked_only", -10000.0, subject_mask=fg_mask)[0]
        self.assertAlmostEqual(float(al_keep["obj"]["subject_mask"][0, 32, 32]), 0.0, places=5)
        self.assertAlmostEqual(float(al_keep["obj"]["subject_mask"][0, 0, 0]), 1.0, places=5)


    def test_v0261_audit_regressions_vlm_merge_and_staged_mask_and_cond_only(self):
        # 1. Fix #1: Auto Style Director + VLM caption MUST honor auto_merge="probe text" even when
        #    H3StyleTokensSimple has default merge="image tokens" (never clobbering back to image tokens!)
        class _FakeH3Clip:
            def __init__(self):
                self.seen_texts = []
            def tokenize(self, text, images=None):
                self.seen_texts.append((text, len(images or [])))
                return {"text": text, "n_img": len(images or [])}
            def encode_from_tokens_scheduled(self, tokens):
                n_img = tokens["n_img"]
                txt = tokens["text"]
                n_vis = 4 if n_img > 0 else 0
                n_txt = 6 if txt else 0
                tot = max(1, n_vis + n_txt)
                tags = torch.tensor([0] * n_vis + [1] * (tot - n_vis), dtype=torch.long)
                return [[torch.randn(1, tot, 16), {"minimax_token_tags": tags}]]

        vlm = _FakeVLMClip(
            "REGIME: 3d_craft\nCLUTTERED_BG: yes\nTINY_DETAIL: no\n"
            "CAPTION: Hand-stitched wool felt texture with tactile stitched seams."
        )
        bokeh_img = self._make_bokeh_craft()
        plan = ad.build_director_plan(bokeh_img, task="V2V Full Restyle", vlm_clip=vlm)
        clip = _FakeH3Clip()
        # Simulate V2V positive with 4 <Video 1> vision tokens (tag=0) + 4 text tokens (tag=1)
        pos_orig_t = torch.randn(1, 8, 16)
        pos_in = [[pos_orig_t.clone(), {"minimax_token_tags": torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])}]]

        out_cond, style_prompt, insp = pkg.run_style_tokens(
            clip, plan["style_image"], merge="image tokens", placement="before prompt", token_side=448,
            positive=pos_in, style_start=0.30, addons=plan["st_addons"],
        )
        # VLM caption MUST have been encoded (not discarded!)
        self.assertTrue(any("Hand-stitched wool felt" in t for t, _ in clip.seen_texts))
        # Because style_start=0.30, out_cond has [early_plain_cond, late_styled_cond]
        self.assertEqual(len(out_cond), 2)
        # Fix #2: early_plain_cond MUST be bit-identical to original <Video 1> positive (not touched by auto bokeh mask!)
        self.assertTrue(torch.allclose(out_cond[0][0], pos_orig_t, atol=1e-7))
        self.assertAlmostEqual(out_cond[0][1]["end_percent"], 0.30)
        self.assertAlmostEqual(out_cond[1][1]["start_percent"], 0.30)
        # Late styled cond MUST have probe_text appended AFTER prompt (0 style vision tokens, 6 text tokens -> 8 + 6 = 14)
        self.assertEqual(out_cond[1][0].shape[1], 14)
        self.assertEqual(out_cond[1][1]["h3_style_token_span"], (8, 14))

        # 2. Fix #3: AshMoTVH3AutoStyleDirector keeps `style_type` at the END of inputs for GUI workflow compatibility
        dir_in_ids = [i.id for i in pkg.AshMoTVH3AutoStyleDirector.define_schema().inputs]
        self.assertEqual(dir_in_ids[-1], "style_type")

        # 3. Fix #4: update() with apply_to="cond_only" still updates self.progress on uncond pass,
        #    and step_progress handles 0..1000 timestep fallback cleanly
        self.assertAlmostEqual(hs.step_progress(800.0, None), 0.2, places=5)
        cfg = hs.SharedConfig(apply_to="cond_only", start_percent=0.2)
        st_u = hs.SharedState(cfg, torch.zeros(1, 4, 1, 4, 4))
        st_u.update({"cond_or_uncond": [1], "sigmas": torch.tensor([0.3]), "sample_sigmas": torch.linspace(1.0, 0.0, 11)},
                    torch.tensor([0.3]))
        self.assertFalse(st_u.active)
        self.assertAlmostEqual(st_u.progress, 7.0 / 9.0, places=5)


    def test_v0262_h3_image_adain_with_latent_shapes_color_mask_and_block_gated_capture(self):
        # 1. Exact user crash reproduction: H3-Image 5D tensor [1, 24, 1, 16, 16] with latent_shapes=[(1, 24, 1, 16, 16)]
        t_img = torch.randn(1, 24, 1, 16, 16)
        shapes_1 = [(1, 24, 1, 16, 16)]
        self.assertFalse(hs._is_packed_flat_latent(t_img, shapes_1))
        lv = hs.latent_video(t_img, shapes_1)
        self.assertEqual(tuple(lv.shape), (1, 24, 1, 16, 16))
        cal = hs.color_calibrate(lv, torch.randn(1, 24, 12, 12), 0.5, ref_mask=torch.rand(1, 1, 32, 32), preserve_luma=0.5)
        rebuilt = hs.with_latent_video(t_img, cal, shapes_1)
        self.assertEqual(tuple(rebuilt.shape), (1, 24, 1, 16, 16))
        self.assertTrue(torch.isfinite(rebuilt).all())

        # Batch > 1 single-stream latent with latent_shapes=[(1, ...)] must also NOT be treated as flat-packed
        t_b2 = torch.randn(2, 24, 1, 8, 8)
        self.assertFalse(hs._is_packed_flat_latent(t_b2, [(1, 24, 1, 8, 8)]))
        self.assertEqual(tuple(hs.with_latent_video(t_b2, t_b2 * 0.5, [(1, 24, 1, 8, 8)]).shape), (2, 24, 1, 8, 8))

        # Legacy flat-packed multi-stream [B, n_vid + n_aud] MUST still slice and write back cleanly
        shapes_av = [(1, 4, 2, 4, 4), (1, 8, 2, 2)]
        n_v = 4 * 2 * 4 * 4
        n_a = 8 * 2 * 2
        t_flat = torch.randn(2, n_v + n_a)
        self.assertTrue(hs._is_packed_flat_latent(t_flat, shapes_av))
        v_flat = hs.latent_video(t_flat, shapes_av)
        self.assertEqual(tuple(v_flat.shape), (2, 4, 2, 4, 4))
        w_flat = hs.with_latent_video(t_flat, v_flat * 2.0, shapes_av)
        self.assertEqual(tuple(w_flat.shape), (2, n_v + n_a))
        self.assertTrue(torch.allclose(w_flat[:, n_v:], t_flat[:, n_v:]))

        # 2. Full H3-Image forward with base_model.latent_shapes=[(1, 4, 1, 4, 4)] + Output AdaIN + color_calibration
        #    + block-gated _capture (only block 2 should store channel_stats when output_adain_blocks={2})
        torch.manual_seed(62)
        with torch.no_grad():
            dm = FakeDM(n_blocks=3, is_image=True, pos_dims=3)
            dm.audio_latents_dim = 32  # simulate metadata keeping non-zero audio_latents_dim
            dm.audio_enabled = False
            mp = FakePatcher(dm)
            mp.model.latent_shapes = [(1, 4, 1, 4, 4)]
            self.assertTrue(hs.is_h3_image_model(mp.model))

            x_5d = torch.randn(1, 4, 1, 4, 4)
            ref_4d = torch.randn(1, 4, 4, 4)
            ctx = torch.randn(1, 4, 32)
            rmask = torch.rand(1, 1, 16, 16)
            cfg = hs.SharedConfig(
                share_mode="fixed", ref_share_start=0.25, ref_share_end=0.25,
                output_adain=0.4, output_adain_schedule="constant",
                output_adain_scope="whole_clip", output_adain_blocks=frozenset({2}),
                color_calibration=0.5, color_calibration_schedule="constant",
                preserve_luma=0.5, start_percent=0.1, end_percent=0.65,
            )
            st_obj, _ = hs.register(mp, cfg, ref_4d, ref_mask=rmask, is_image_model=True)
            opts = _make_opts(mp, 0.5)
            # Use 6-step PDD sigmas: step 3 (sigma=0.75, progress=0.60 <= 0.65) -> ACTIVE; step 5 (sigma=0.232, progress=1.0) -> INACTIVE
            opts["sample_sigmas"] = torch.tensor([1.0, 0.9675, 0.8875, 0.75, 0.5328, 0.2320, 0.0])
            opts["sigmas"] = torch.tensor([0.75])
            out = st_obj.apply_model_wrapper(
                FakeExecutor(mp.model), x_5d, torch.tensor([0.75]), None, ctx, None, opts,
                latent_shapes=[(1, 4, 1, 4, 4)],
            )
            self.assertEqual(tuple(out.shape), (1, 4, 1, 4, 4))
            self.assertTrue(torch.isfinite(out).all())
            # Block-gated _capture: only block 2 should have channel_stats (len==3); blocks 0 & 1 have len==2!
            self.assertEqual(len(st_obj.bank[0]), 2)
            self.assertEqual(len(st_obj.bank[1]), 2)
            self.assertEqual(len(st_obj.bank[2]), 3)

            # On step 5 (sigma=0.5328 -> progress=0.80 > end_percent=0.65): Shared Attention MUST be inactive!
            opts["sigmas"] = torch.tensor([0.5328])
            st_obj.apply_model_wrapper(
                FakeExecutor(mp.model), x_5d, torch.tensor([0.5328]), None, ctx, None, opts,
                latent_shapes=[(1, 4, 1, 4, 4)],
            )
            self.assertFalse(st_obj.active)

        # 3. Simple node exposes end_percent at the end of its widget inputs & overrides Auto Director soft_keys
        s_in = [i.id for i in pkg.AshMoTVH3SharedAttentionSimple.define_schema().inputs]
        self.assertEqual(s_in[-2], "end_percent")
        self.assertEqual(s_in[-1], "addons")
        plan_img = ad.build_director_plan(self._make_painterly(), task="H3-Image T2I Style")
        f_def, _ = pkg.resolve_fields({"end_percent": 1.0}, plan_img["sa_addons"])
        self.assertAlmostEqual(f_def["end_percent"], 0.65)
        f_usr, _ = pkg.resolve_fields({"end_percent": 0.80}, plan_img["sa_addons"])
        self.assertAlmostEqual(f_usr["end_percent"], 0.80)


if __name__ == "__main__":
    unittest.main()
