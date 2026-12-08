import torch
from torch import nn
import torch.nn.functional as F
from collections import OrderedDict
import copy
import json
import os
import math
from einops import rearrange
from models.MeshMAE import Mesh_encoder
from models.pointnet import PointNetEncoder
from timm.models.vision_transformer import Block
from utils.builder import MODELS


DEFAULT_SLOT_TO_FDI = (
    18, 17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27, 28,
    48, 47, 46, 45, 44, 43, 42, 41,
    31, 32, 33, 34, 35, 36, 37, 38,
)


def build_field_to_tooth_relevance(slot_to_fdi):
    """Return the fixed 32-to-10 clinical field relevance matrix.

    Columns follow ``datasets.text_variants.FIELD_ORDER``.  The matrix is used
    as a *soft* attention prior; it never prevents a tooth from attending to a
    nominally non-local field.
    """
    relevance = torch.zeros((len(slot_to_fdi), 10), dtype=torch.float32)
    for slot, fdi in enumerate(slot_to_fdi):
        quadrant = int(fdi) // 10
        tooth_number = int(fdi) % 10
        is_upper = quadrant in (1, 2)
        is_lower = quadrant in (3, 4)
        is_right = quadrant in (1, 4)
        is_left = quadrant in (2, 3)
        is_anterior = tooth_number <= 3
        is_incisor = tooth_number <= 2
        is_posterior = tooth_number >= 4
        is_canine_or_posterior = tooth_number >= 3

        relevance[slot, 0] = float(is_anterior)  # midline
        relevance[slot, 1] = float(is_posterior)  # posterior cross/scissor bite
        relevance[slot, 2] = float(is_upper and is_incisor)  # upper inclination
        relevance[slot, 3] = float(is_lower and is_incisor)  # lower inclination
        relevance[slot, 4] = float(is_upper and is_posterior)  # upper expansion
        relevance[slot, 5] = float(is_lower and is_posterior)  # lower expansion
        relevance[slot, 6] = float(is_right and is_canine_or_posterior)
        relevance[slot, 7] = float(is_left and is_canine_or_posterior)
        relevance[slot, 8] = float(is_anterior)  # overbite
        relevance[slot, 9] = float(is_anterior)  # overjet

    if not torch.all(relevance.sum(dim=0) > 0):
        raise ValueError("every clinical field must be relevant to at least one tooth")
    return relevance


def validate_attribute_vocab_file(path, expected_num_embeddings=None, expected_num_fields=None):
    """Load and strictly validate the persisted train-only attribute vocabulary."""
    if not path:
        raise ValueError("model.attribute_vocab is required for attribute_embedding")
    with open(path, "r", encoding="utf-8") as vocab_file:
        vocab = json.load(vocab_file)

    fields = vocab.get("fields")
    categories = vocab.get("categories")
    special_tokens = vocab.get("special_tokens")
    if not isinstance(fields, list) or not fields or any(
        not isinstance(field, str) or not field for field in fields
    ):
        raise ValueError("attribute vocab fields must be a non-empty list of strings")
    if len(fields) != len(set(fields)):
        raise ValueError("attribute vocab fields must be unique")
    if expected_num_fields is not None and len(fields) != int(expected_num_fields):
        raise ValueError(
            f"attribute vocab has {len(fields)} fields, expected {int(expected_num_fields)}"
        )
    if not isinstance(categories, list) or not categories:
        raise ValueError("attribute vocab categories must be a non-empty list")
    if not isinstance(special_tokens, dict) or set(special_tokens) != {"UNK", "MASK"}:
        raise ValueError("attribute vocab special_tokens must contain exactly UNK and MASK")

    category_ids = []
    category_keys = set()
    for item in categories:
        if not isinstance(item, dict):
            raise ValueError("each attribute category must be an object")
        category_id = item.get("id")
        field_index = item.get("field_index")
        field = item.get("field")
        value = item.get("value")
        if isinstance(category_id, bool) or not isinstance(category_id, int):
            raise ValueError("attribute category IDs must be integers")
        if isinstance(field_index, bool) or not isinstance(field_index, int):
            raise ValueError("attribute field_index values must be integers")
        if field_index < 0 or field_index >= len(fields) or field != fields[field_index]:
            raise ValueError(
                f"attribute category {category_id} has inconsistent field/field_index"
            )
        if not isinstance(value, str) or not value:
            raise ValueError(f"attribute category {category_id} must have a non-empty value")
        key = (field, value)
        if key in category_keys:
            raise ValueError(f"duplicate attribute category: {field}={value!r}")
        category_keys.add(key)
        category_ids.append(category_id)

    expected_category_ids = list(range(len(categories)))
    if sorted(category_ids) != expected_category_ids:
        raise ValueError(
            "attribute category IDs must be unique and contiguous from 0 to "
            f"{len(categories) - 1}"
        )

    special_ids = []
    for name in ("UNK", "MASK"):
        token_id = special_tokens[name]
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise ValueError(f"attribute special token {name} must have an integer ID")
        special_ids.append(token_id)
    expected_special_ids = [len(categories), len(categories) + 1]
    if special_ids != expected_special_ids:
        raise ValueError(
            f"attribute special token IDs must be UNK={expected_special_ids[0]} and "
            f"MASK={expected_special_ids[1]}"
        )

    num_embeddings = len(categories) + len(special_ids)
    if expected_num_embeddings is not None and num_embeddings != int(expected_num_embeddings):
        raise ValueError(
            f"attribute vocab needs {num_embeddings} embeddings, "
            f"config requests {int(expected_num_embeddings)}"
        )
    return {
        "path": os.path.abspath(path),
        "num_fields": len(fields),
        "num_categories": len(categories),
        "num_embeddings": num_embeddings,
        "special_tokens": dict(special_tokens),
    }

# ================= Direct MLP Regressor =================
class DirectRegressorMLP(nn.Module):
    def __init__(self, in_features, num_teeth=32, out_dim=9):
        """
        Direct MLP regression head for 6DoF prediction

        Args:
            in_features: Input feature dimension (final_dim)
            num_teeth: Number of teeth (default: 32)
            out_dim: Output dimension, 9 for 6DoF (3 Translation + 6 Rotation)
        """
        super(DirectRegressorMLP, self).__init__()

        self.regressor = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),

            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),

            nn.Linear(256, out_dim)  # Output [BS, 32, 9]
        )

    def forward(self, final_feat):
        """
        Args:
            final_feat: [BS, 32, in_features]
        Returns:
            [BS, 32, 9] - 6DoF parameters (3 translation + 6 rotation)
        """
        return self.regressor(final_feat)
# =========================================================


class CrossAttention(nn.Module):
    """
    Cross-Attention module for multimodal fusion (similar to MulT)
    Key/Value: main modality
    Query: secondary modality

    Supports different dimensions for main (K/V) and secondary (Q) via projection layers.
    """
    def __init__(self, embed_dim, num_heads=8, dropout=0.1, key_dim=None):
        """
        Args:
            embed_dim: Query dimension (secondary modality)
            key_dim: Key/Value dimension (main modality), if None, use embed_dim
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.key_dim = key_dim if key_dim is not None else embed_dim

        # Projection layers for key/value if dimensions differ
        if self.key_dim != self.embed_dim:
            self.key_proj = nn.Linear(self.key_dim, self.embed_dim)
            self.value_proj = nn.Linear(self.key_dim, self.embed_dim)
        else:
            self.key_proj = None
            self.value_proj = None

        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(self.embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.embed_dim * 4, self.embed_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(self.embed_dim)

    def forward(self, main_feat, secondary_feat):
        """
        Args:
            main_feat: [B, seq_len_main, key_dim] for Key/Value
            secondary_feat: [B, seq_len_secondary, embed_dim] for Query
        Returns:
            output: [B, seq_len_secondary, embed_dim]
        """
        query = secondary_feat
        key_value = main_feat

        # Project K/V if dimensions differ
        if self.key_proj is not None:
            key = self.key_proj(key_value)
            value = self.value_proj(key_value)
        else:
            key = key_value
            value = key_value

        # Cross-attention
        attn_out, _ = self.multihead_attn(query, key, value)
        query = self.norm(query + attn_out)

        # FFN
        ffn_out = self.ffn(query)
        query = self.norm2(query + ffn_out)

        return query


class FieldToToothRouter(nn.Module):
    """Route ten clinical field tokens to tooth-level geometry queries.

    The output contains only values aggregated from clinical tokens.  Geometry
    is used to form the query, but is deliberately not added as a residual so
    that this branch cannot become an extra geometry-only shortcut.
    """

    def __init__(
        self,
        field_dim,
        geometry_dim,
        num_heads=8,
        dropout=0.1,
        slot_to_fdi=DEFAULT_SLOT_TO_FDI,
        anatomical_bias_strength=1.0,
    ):
        super().__init__()
        if field_dim % num_heads != 0:
            raise ValueError(
                f"field_dim ({field_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.field_dim = int(field_dim)
        self.num_heads = int(num_heads)
        self.anatomical_bias_strength = float(anatomical_bias_strength)
        self.geometry_query = nn.Sequential(
            nn.Linear(geometry_dim, field_dim),
            nn.LayerNorm(field_dim),
            nn.GELU(),
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=field_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(field_dim)
        self.ffn = nn.Sequential(
            nn.Linear(field_dim, field_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(field_dim * 2, field_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(field_dim)
        self.register_buffer(
            "field_to_tooth_relevance",
            build_field_to_tooth_relevance(slot_to_fdi),
            persistent=True,
        )

    def _attention_bias(self, tooth_indices, dtype):
        if tooth_indices.ndim != 2:
            raise ValueError(
                f"tooth_indices must have shape [B, N], got {tuple(tooth_indices.shape)}"
            )
        if tooth_indices.numel() and (
            tooth_indices.min().item() < 0
            or tooth_indices.max().item() >= self.field_to_tooth_relevance.shape[0]
        ):
            raise ValueError(
                "tooth_indices are outside the configured field-to-tooth relevance matrix"
            )
        bias = self.field_to_tooth_relevance[tooth_indices]
        bias = bias.to(dtype=dtype) * self.anatomical_bias_strength
        # MultiheadAttention expects [B * H, N, T] for a per-sample mask.
        return bias.repeat_interleave(self.num_heads, dim=0)

    def forward(self, field_tokens, geometry_tokens, tooth_indices):
        if field_tokens.ndim != 3:
            raise ValueError(
                f"field_tokens must have shape [B, T, C], got {tuple(field_tokens.shape)}"
            )
        if geometry_tokens.ndim != 3:
            raise ValueError(
                "geometry_tokens must have shape [B, N, C], got "
                f"{tuple(geometry_tokens.shape)}"
            )
        if field_tokens.shape[0] != geometry_tokens.shape[0]:
            raise ValueError("field and geometry token batch sizes must match")
        if field_tokens.shape[1] != self.field_to_tooth_relevance.shape[1]:
            raise ValueError(
                f"expected {self.field_to_tooth_relevance.shape[1]} clinical fields, "
                f"got {field_tokens.shape[1]}"
            )
        if tooth_indices.shape != geometry_tokens.shape[:2]:
            raise ValueError(
                "tooth_indices must match geometry [B, N], got "
                f"{tuple(tooth_indices.shape)} and {tuple(geometry_tokens.shape[:2])}"
            )

        query = self.geometry_query(geometry_tokens)
        attention_bias = self._attention_bias(tooth_indices, query.dtype)
        routed, attention_weights = self.attention(
            query,
            field_tokens,
            field_tokens,
            attn_mask=attention_bias,
            need_weights=True,
            average_attn_weights=True,
        )
        routed = self.norm(routed)
        routed = self.norm2(routed + self.ffn(routed))
        return routed, attention_weights


class SelfAttention(nn.Module):
    """
    Self-Attention module for intra-modal processing
    """
    def __init__(self, embed_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        """
        Args:
            x: [B, seq_len, embed_dim]
        Returns:
            output: [B, seq_len, embed_dim]
        """
        # Self-attention
        attn_out, _ = self.multihead_attn(x, x, x)
        x = self.norm(x + attn_out)

        # FFN
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)

        return x


class SelfAttentionStack(nn.Module):
    """
    Stacked self-attention layers for deep intra-modal fusion.
    """
    def __init__(self, embed_dim, depth=1, num_heads=8, dropout=0.1):
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.layers = nn.ModuleList([
            SelfAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(depth)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class FDISemanticPositionEmbedding(nn.Module):
    def __init__(self, embed_dim, slot_to_fdi):
        super().__init__()
        self.jaw_embed = nn.Embedding(2, embed_dim)
        self.side_embed = nn.Embedding(2, embed_dim)
        self.midline_embed = nn.Embedding(8, embed_dim)
        self.semantic_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU()
        )
        self.register_buffer("slot_to_fdi", torch.as_tensor(slot_to_fdi, dtype=torch.long), persistent=False)

    def get_fdi_indices(self, tooth_indices):
        if tooth_indices.max().item() >= self.slot_to_fdi.numel() or tooth_indices.min().item() < 0:
            raise ValueError(
                f"tooth_indices must be in [0, {self.slot_to_fdi.numel() - 1}], "
                f"got min={tooth_indices.min().item()}, max={tooth_indices.max().item()}."
            )
        fdi_codes = self.slot_to_fdi[tooth_indices]
        quadrant = fdi_codes // 10
        tooth_num = fdi_codes % 10

        jaw_idx = ((quadrant == 3) | (quadrant == 4)).long()
        side_idx = ((quadrant == 1) | (quadrant == 4)).long()
        midline_idx = (tooth_num - 1).clamp(min=0, max=7).long()
        return jaw_idx, side_idx, midline_idx

    def forward(self, x, tooth_indices):
        jaw_idx, side_idx, midline_idx = self.get_fdi_indices(tooth_indices)
        jaw_pe = self.jaw_embed(jaw_idx)
        side_pe = self.side_embed(side_idx)
        midline_pe = self.midline_embed(midline_idx)
        combined_pe = self.semantic_proj(jaw_pe + side_pe + midline_pe)
        return x + combined_pe


class SpatialSinusoidalPositionEmbedding(nn.Module):
    def __init__(self, embed_dim, num_frequencies=10):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_frequencies = num_frequencies

        # 3 (x,y,z) * num_frequencies * 2 (sin, cos)
        spatial_in_dim = 3 * num_frequencies * 2
        self.spatial_proj = nn.Sequential(
            nn.Linear(spatial_in_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, embed_dim),
        )

    def forward(self, centroids, x):
        """
        centroids: [B, N, 3] physical 3D centroids
        x: [B, N, embed_dim] branch feature
        """
        if centroids.dim() != 3 or centroids.shape[-1] != 3:
            raise ValueError(f"centroids must have shape [B, N, 3], got {tuple(centroids.shape)}")
        if x.dim() != 3:
            raise ValueError(f"x must have shape [B, N, C], got {tuple(x.shape)}")
        if centroids.shape[0] != x.shape[0] or centroids.shape[1] != x.shape[1]:
            raise ValueError(
                f"centroids and x must match on [B, N], got centroids={tuple(centroids.shape)}, x={tuple(x.shape)}"
            )

        bsz, num_slots, _ = centroids.shape
        centroids_f = centroids.float()
        device = centroids_f.device

        # 2^0, 2^1, ..., 2^(L-1)
        freq_bands = (2 ** torch.arange(self.num_frequencies, device=device, dtype=centroids_f.dtype))

        # [B, N, 3, L]
        pts = centroids_f.unsqueeze(-1) * freq_bands
        pts_sin = torch.sin(pts * math.pi)
        pts_cos = torch.cos(pts * math.pi)

        # [B, N, 3, L] * 2 -> [B, N, 3*2*L]
        spatial_pe_raw = torch.cat([pts_sin, pts_cos], dim=-1).reshape(bsz, num_slots, -1)
        spatial_pe_projected = self.spatial_proj(spatial_pe_raw).to(dtype=x.dtype)
        return x + spatial_pe_projected


@MODELS.register_module()
class SSMT(nn.Module):
    def __init__(self,config):
        super(SSMT, self).__init__()
        self.debug = getattr(config, 'debug', False)
        self.debug_stats = getattr(config, 'debug_stats', True)
        self.debug_max_forwards = max(0, int(getattr(config, 'debug_max_forwards', 2)))
        self.debug_rank0_only = getattr(config, 'debug_rank0_only', True)
        self.debug_check_finite = getattr(config, 'debug_check_finite', False)
        self._debug_forward_count = 0
        configured_representation = getattr(config, 'text_representation', None)
        if configured_representation is None:
            configured_representation = 'pubmedbert' if bool(getattr(config, 'use_text', True)) else 'none'
        self.text_representation = str(configured_representation)
        if self.text_representation not in {'pubmedbert', 'attribute_embedding', 'none'}:
            raise ValueError(f"Unknown text_representation: {self.text_representation}")
        self.use_text = self.text_representation != 'none'
        if hasattr(config, 'use_text') and bool(config.use_text) != self.use_text:
            raise ValueError(
                f"use_text={config.use_text} conflicts with "
                f"text_representation={self.text_representation}"
            )
        configured_conditioning = str(getattr(config, 'text_conditioning', 'legacy_pool'))
        if self.use_text:
            if configured_conditioning not in {'legacy_pool', 'direct_field_to_tooth'}:
                raise ValueError(
                    f"Unknown text_conditioning for SSMT: {configured_conditioning}"
                )
            if (
                configured_conditioning == 'direct_field_to_tooth'
                and self.text_representation != 'attribute_embedding'
            ):
                raise ValueError(
                    "direct_field_to_tooth currently requires attribute_embedding"
                )
            self.text_conditioning = configured_conditioning
        else:
            self.text_conditioning = 'none'

        text_input_dim = getattr(config, 'text_input_dim', 768)
        mesh_encoder_dim = getattr(config, 'mesh_encoder_dim', 768)
        mesh_feat_dim = getattr(config, 'mesh_feat_dim', 1024)
        pointnet_output_dim = getattr(config, 'pointnet_output_dim', 1024)
        global_dim = getattr(config, 'global_dim', pointnet_output_dim)
        self.use_spatial_pe = getattr(config, 'use_spatial_pe', True)
        self.spatial_num_frequencies = getattr(config, 'spatial_num_frequencies', 10)
        text_depth = getattr(config, 'text_depth', 2)
        text_num_heads = getattr(config, 'text_num_heads', 8)
        local_depth = getattr(config, 'mesh_depth', 1)
        pointnet_depth = getattr(config, 'pointnet_depth', 1)
        cross_attn_num_heads = getattr(config, 'cross_attn_num_heads', 8)
        self_attn_num_heads = getattr(config, 'self_attn_num_heads', 8)
        mesh_num_heads = getattr(config, 'mesh_num_heads', 8)
        pointnet_num_heads = getattr(config, 'pointnet_num_heads', 8)
        deep_fusion_depth = int(getattr(config, 'deep_fusion_depth', 1))
        attn_dropout = getattr(config, 'attn_dropout', getattr(config, 'cross_attn_dropout', 0.1))
        final_dim = getattr(config, 'final_dim', 1024)
        if deep_fusion_depth < 1:
            raise ValueError(f"deep_fusion_depth must be >= 1, got {deep_fusion_depth}")

        # === Branch 1: Text Encoder ===
        self.text_input_dim = text_input_dim
        self.text_dim = getattr(config, 'text_dim', text_input_dim)
        self.text_num_heads = text_num_heads
        if self.use_text:
            if self.text_representation == 'pubmedbert':
                # Keep this module name and shape unchanged for existing FULL checkpoints.
                self.text_embedding = nn.Linear(text_input_dim, self.text_dim)
            else:
                self.attribute_num_embeddings = int(getattr(config, 'attribute_num_embeddings', 33))
                self.attribute_num_fields = int(getattr(config, 'attribute_num_fields', 10))
                attribute_vocab_path = getattr(config, 'attribute_vocab', None)
                self.attribute_vocab_metadata = (
                    validate_attribute_vocab_file(
                        attribute_vocab_path,
                        expected_num_embeddings=self.attribute_num_embeddings,
                        expected_num_fields=self.attribute_num_fields,
                    )
                    if attribute_vocab_path is not None else None
                )
                self.attribute_embedding = nn.Embedding(
                    self.attribute_num_embeddings, self.text_dim
                )
                self.text_field_embedding = nn.Embedding(
                    self.attribute_num_fields, self.text_dim
                )
            self.text_blocks = nn.ModuleList([
                Block(self.text_dim, self.text_num_heads, qkv_bias=True)
                for _ in range(text_depth)
            ])

        # === Branch 2: Local Mesh Encoder ===
        self.encoder = Mesh_encoder()
        self.encoder.requires_grad_(False)
        # Project Mesh_encoder output (768) to target dimension
        self.mesh_output_proj = nn.Linear(mesh_encoder_dim, mesh_feat_dim)
        self.mesh_feat_dim = mesh_feat_dim
        self.mesh_num_heads = mesh_num_heads
        self.blocks = nn.ModuleList([
            Block(self.mesh_feat_dim, self.mesh_num_heads, qkv_bias=True)
            for _ in range(local_depth)
        ])

        # === Branch 3: Global PointNet Encoder ===
        self.global_encoder = PointNetEncoder()
        self.global_dim = global_dim
        self.pointnet_num_heads = pointnet_num_heads
        self.global_blocks = nn.ModuleList([
            Block(self.global_dim, self.pointnet_num_heads, qkv_bias=True)
            for _ in range(pointnet_depth)
        ])
        self.cross_attn_num_heads = cross_attn_num_heads
        self.self_attn_num_heads = self_attn_num_heads
        self.deep_fusion_depth = deep_fusion_depth

        if self.use_text and self.text_dim % self.cross_attn_num_heads != 0:
            raise ValueError(
                f"text_dim ({self.text_dim}) must be divisible by cross_attn_num_heads ({self.cross_attn_num_heads})"
            )
        if self.use_text and self.text_dim % self.text_num_heads != 0:
            raise ValueError(
                f"text_dim ({self.text_dim}) must be divisible by text_num_heads ({self.text_num_heads})"
            )
        if self.mesh_feat_dim % self.mesh_num_heads != 0:
            raise ValueError(
                f"mesh_feat_dim ({self.mesh_feat_dim}) must be divisible by mesh_num_heads ({self.mesh_num_heads})"
            )
        if self.mesh_feat_dim % self.cross_attn_num_heads != 0:
            raise ValueError(
                f"mesh_feat_dim ({self.mesh_feat_dim}) must be divisible by "
                f"cross_attn_num_heads ({self.cross_attn_num_heads})"
            )
        if self.global_dim % self.cross_attn_num_heads != 0:
            raise ValueError(
                f"global_dim ({self.global_dim}) must be divisible by "
                f"cross_attn_num_heads ({self.cross_attn_num_heads})"
            )
        if self.global_dim % self.pointnet_num_heads != 0:
            raise ValueError(
                f"global_dim ({self.global_dim}) must be divisible by "
                f"pointnet_num_heads ({self.pointnet_num_heads})"
            )
        text_self_dim = (
            2 * self.text_dim
            if self.text_conditioning == 'legacy_pool'
            else self.text_dim
        )
        if self.use_text and text_self_dim % self.self_attn_num_heads != 0:
            raise ValueError(
                f"text self-attention dim ({text_self_dim}) must be divisible by "
                f"self_attn_num_heads ({self.self_attn_num_heads})"
            )
        if (2 * self.mesh_feat_dim) % self.self_attn_num_heads != 0:
            raise ValueError(
                f"2 * mesh_feat_dim ({2 * self.mesh_feat_dim}) must be divisible by "
                f"self_attn_num_heads ({self.self_attn_num_heads})"
            )
        if (2 * self.global_dim) % self.self_attn_num_heads != 0:
            raise ValueError(
                f"2 * global_dim ({2 * self.global_dim}) must be divisible by "
                f"self_attn_num_heads ({self.self_attn_num_heads})"
            )

        # === Feature Projection Layers (before Cross-Attention) ===
        if self.use_text:
            self.text_feat_proj = nn.Linear(self.text_dim, self.text_dim)
        self.mesh_feat_proj = nn.Linear(self.mesh_feat_dim, self.mesh_feat_dim)
        self.pointnet_feat_proj = nn.Linear(pointnet_output_dim, self.global_dim)
        if self.use_text:
            self.text_feat_norm = nn.LayerNorm(self.text_dim)
        self.mesh_feat_norm = nn.LayerNorm(self.mesh_feat_dim)
        self.pointnet_feat_norm = nn.LayerNorm(self.global_dim)

        # === Position Embedding for Stage-1 Branch Features ===
        slot_to_fdi = getattr(config, 'slot_to_fdi', DEFAULT_SLOT_TO_FDI)
        if self.use_text:
            self.text_pos_pe = FDISemanticPositionEmbedding(embed_dim=self.text_dim, slot_to_fdi=slot_to_fdi)
        self.mesh_pos_pe = FDISemanticPositionEmbedding(embed_dim=self.mesh_feat_dim, slot_to_fdi=slot_to_fdi)
        self.pointnet_pos_pe = FDISemanticPositionEmbedding(embed_dim=self.global_dim, slot_to_fdi=slot_to_fdi)
        if self.use_spatial_pe:
            if self.use_text:
                self.text_spatial_pe = SpatialSinusoidalPositionEmbedding(
                    embed_dim=self.text_dim,
                    num_frequencies=self.spatial_num_frequencies,
                )
            self.mesh_spatial_pe = SpatialSinusoidalPositionEmbedding(
                embed_dim=self.mesh_feat_dim,
                num_frequencies=self.spatial_num_frequencies,
            )
            self.pointnet_spatial_pe = SpatialSinusoidalPositionEmbedding(
                embed_dim=self.global_dim,
                num_frequencies=self.spatial_num_frequencies,
            )
        else:
            if self.use_text:
                self.text_spatial_pe = None
            self.mesh_spatial_pe = None
            self.pointnet_spatial_pe = None

        # === Cross-Attention: Pairwise Interactions (6 pairs) ===
        # Convention: main modality is K/V, secondary modality is Q.
        # Output always follows secondary modality dimension (embed_dim).

        if self.use_text and self.text_conditioning == 'legacy_pool':
            # Secondary Text branch: (Mesh -> Text), (PointNet -> Text)
            self.text_cross_mesh = CrossAttention(
                embed_dim=self.text_dim,       # Q: Text
                key_dim=self.mesh_feat_dim,    # K/V: Mesh
                num_heads=self.cross_attn_num_heads,
                dropout=attn_dropout
            )
            self.text_cross_pointnet = CrossAttention(
                embed_dim=self.text_dim,       # Q: Text
                key_dim=self.global_dim,       # K/V: PointNet
                num_heads=self.cross_attn_num_heads,
                dropout=attn_dropout
            )

        if self.use_text:
            # Secondary Mesh branch: (Text -> Mesh)
            self.mesh_cross_text = CrossAttention(
                embed_dim=self.mesh_feat_dim,  # Q: Mesh
                key_dim=self.text_dim,         # K/V: Text
                num_heads=self.cross_attn_num_heads,
                dropout=attn_dropout
            )

        # Geometry-only PCI is shared by FULL and NO_TEXT.
        self.mesh_cross_pointnet = CrossAttention(
            embed_dim=self.mesh_feat_dim,  # Q: Mesh
            key_dim=self.global_dim,       # K/V: PointNet
            num_heads=self.cross_attn_num_heads,
            dropout=attn_dropout
        )

        if self.use_text:
            # Secondary PointNet branch: (Text -> PointNet)
            self.pointnet_cross_text = CrossAttention(
                embed_dim=self.global_dim,     # Q: PointNet
                key_dim=self.text_dim,         # K/V: Text
                num_heads=self.cross_attn_num_heads,
                dropout=attn_dropout
            )

        self.pointnet_cross_mesh = CrossAttention(
            embed_dim=self.global_dim,     # Q: PointNet
            key_dim=self.mesh_feat_dim,    # K/V: Mesh
            num_heads=self.cross_attn_num_heads,
            dropout=attn_dropout
        )

        if self.use_text and self.text_conditioning == 'direct_field_to_tooth':
            self.field_to_tooth_router = FieldToToothRouter(
                field_dim=self.text_dim,
                geometry_dim=self.mesh_feat_dim + self.global_dim,
                num_heads=int(getattr(config, 'routing_num_heads', self.text_num_heads)),
                dropout=attn_dropout,
                slot_to_fdi=slot_to_fdi,
                anatomical_bias_strength=float(
                    getattr(config, 'routing_anatomical_bias_strength', 1.0)
                ),
            )

        # === Self-Attention: Intra-modal Enhancement (3 branches) ===
        if self.use_text:
            self.text_self = SelfAttentionStack(
                embed_dim=text_self_dim,
                depth=self.deep_fusion_depth,
                num_heads=self.self_attn_num_heads,
                dropout=attn_dropout
            )
        self.mesh_self = SelfAttentionStack(
            embed_dim=2 * self.mesh_feat_dim,  # Concat 2 sources
            depth=self.deep_fusion_depth,
            num_heads=self.self_attn_num_heads,
            dropout=attn_dropout
        )
        self.pointnet_self = SelfAttentionStack(
            embed_dim=2 * self.global_dim,  # Concat 2 sources
            depth=self.deep_fusion_depth,
            num_heads=self.self_attn_num_heads,
            dropout=attn_dropout
        )

        # === Final Fusion ===
        fused_dim = 2 * self.mesh_feat_dim + 2 * self.global_dim
        if self.use_text:
            fused_dim += (
                2 * self.text_dim
                if self.text_conditioning == 'legacy_pool'
                else self.text_dim
            )

        self.final_dim = final_dim
        self.fusion_proj = nn.Linear(fused_dim, self.final_dim)
        self.fusion_ln = nn.LayerNorm(self.final_dim)

        # === Direct MLP Regressor ===
        self.regressor = DirectRegressorMLP(in_features=self.final_dim, out_dim=9)
        self.initialze_weights()
        if config.args.encoder_ckpts != '':
            checkpoint = torch.load(
                config.args.encoder_ckpts,
                map_location='cpu',
            )['base_model']
            new_state_dict = OrderedDict()
            for k, v in checkpoint.items():
                name = k.replace('module.', '')
                new_state_dict[name] = v
            self.encoder.load_state_dict(new_state_dict, strict=False)

    def parameter_metadata(self):
        """Return JSON-serializable model-size metadata for experiment records."""
        named_parameters = list(self.named_parameters())
        metadata = {
            'text_representation': self.text_representation,
            'text_conditioning': self.text_conditioning,
            'total_parameters': sum(parameter.numel() for _, parameter in named_parameters),
            'trainable_parameters': sum(
                parameter.numel() for _, parameter in named_parameters if parameter.requires_grad
            ),
            'text_conditioned_parameters': sum(
                parameter.numel()
                for name, parameter in named_parameters
                if name.startswith((
                    'text_', 'attribute_', 'mesh_cross_text.', 'pointnet_cross_text.',
                    'field_to_tooth_router.'
                ))
            ),
        }
        if self.text_representation == 'attribute_embedding':
            metadata.update({
                'attribute_num_embeddings': self.attribute_num_embeddings,
                'attribute_num_fields': self.attribute_num_fields,
                'attribute_category_embedding_parameters': self.attribute_embedding.weight.numel(),
                'attribute_field_embedding_parameters': self.text_field_embedding.weight.numel(),
                'attribute_input_parameters': (
                    self.attribute_embedding.weight.numel()
                    + self.text_field_embedding.weight.numel()
                ),
                'attribute_vocab': self.attribute_vocab_metadata,
            })
        return metadata
    
    def initialze_weights(self):
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
            if isinstance(layer, nn.Conv2d):
                nn.init.xavier_uniform_(layer.weight)
            if isinstance(layer, nn.Conv1d):
                nn.init.xavier_uniform_(layer.weight)

    def _debug_on_this_rank(self):
        if not self.debug_rank0_only:
            return True
        rank = os.getenv("LOCAL_RANK", os.getenv("RANK", "0"))
        try:
            return int(rank) == 0
        except ValueError:
            return rank == "0"

    def _should_log_debug(self):
        if not self.debug:
            return False
        if self.debug_max_forwards <= 0:
            return False
        return self._debug_on_this_rank() and self._debug_forward_count < self.debug_max_forwards

    @staticmethod
    def _tensor_stats_str(tensor):
        if tensor is None:
            return "None"
        if not torch.is_tensor(tensor):
            return f"type={type(tensor).__name__}"
        if tensor.numel() == 0:
            return f"shape={tuple(tensor.shape)} dtype={tensor.dtype} numel=0"

        t = tensor.detach()
        tf = t.float() if not t.is_floating_point() else t
        finite_mask = torch.isfinite(tf)
        finite_count = int(finite_mask.sum().item())
        total = tf.numel()
        nan_count = int(torch.isnan(tf).sum().item())
        inf_count = int(torch.isinf(tf).sum().item())

        if finite_count > 0:
            finite_vals = tf[finite_mask]
            min_v = float(finite_vals.min().item())
            max_v = float(finite_vals.max().item())
            mean_v = float(finite_vals.mean().item())
            std_v = float(finite_vals.std(unbiased=False).item())
            absmax_v = float(finite_vals.abs().max().item())
            stats = (
                f"shape={tuple(t.shape)} dtype={t.dtype} "
                f"min={min_v:.6g} max={max_v:.6g} mean={mean_v:.6g} std={std_v:.6g} absmax={absmax_v:.6g}"
            )
        else:
            stats = f"shape={tuple(t.shape)} dtype={t.dtype} all_non_finite=True"

        return f"{stats} finite={finite_count}/{total} nan={nan_count} inf={inf_count}"

    def _debug_tensor(self, name, tensor, debug_enabled):
        if not debug_enabled or not self.debug_stats:
            return
        print(f"[SSMT][STAT] {name:<24} {self._tensor_stats_str(tensor)}")
        if self.debug_check_finite and torch.is_tensor(tensor):
            if not torch.isfinite(tensor.float()).all():
                raise FloatingPointError(f"[SSMT] Non-finite value detected in tensor: {name}")
        
    def forward(self,faces, feats, centers, Fs, cordinates, centroid, points, text_feature, gt_6dof=None, tooth_indices=None):
        '''
        Args:
            faces: [bs,32,256,64,3] - Mesh faces
            feats: [bs,32,10,256,64] - Mesh features
            centers: [bs,32,256,64,3] - Mesh centers
            Fs: [bs,32] - Number of faces per tooth
            cordinates: [bs,32,256,64,9] - Mesh coordinates
            centroid: [bs,32,3] - Physical centroid coordinates used for sinusoidal spatial PE (when enabled)
            points: [bs,32,2048,3] - Point clouds
            text_feature: PubMedBERT [bs,10,text_input_dim] or attribute IDs [bs,10];
                ignored when text_representation='none'
            gt_6dof: [bs,32,9] - Ground truth 6DoF (optional, for loss calculation)
            tooth_indices: [bs,32] - Optional tooth slot indices for semantic position embedding
        Returns:
            dofs: [bs,32,9] - 6DoF parameters (3 translation + 6 rotation)
            patient_feats: dict - intermediate features for NCE
        '''
        debug_enabled = self._should_log_debug()
        if debug_enabled:
            print(f"\n[SSMT][Forward {self._debug_forward_count + 1}/{self.debug_max_forwards}] {'=' * 60}")
            self._debug_tensor("input/faces", faces, debug_enabled)
            self._debug_tensor("input/feats", feats, debug_enabled)
            self._debug_tensor("input/centers", centers, debug_enabled)
            self._debug_tensor("input/Fs", Fs, debug_enabled)
            self._debug_tensor("input/cordinates", cordinates, debug_enabled)
            self._debug_tensor("input/centroid", centroid, debug_enabled)
            self._debug_tensor("input/points", points, debug_enabled)
            if self.use_text:
                self._debug_tensor("input/text_feature", text_feature, debug_enabled)
            self._debug_tensor("input/gt_6dof", gt_6dof, debug_enabled)

        n = faces.shape[1]

        # === Branch 1: Text Encoder ===
        text_emb = None
        if self.use_text:
            if text_feature is None:
                raise ValueError("text_feature is required when use_text=True")
            if self.text_representation == 'pubmedbert':
                if text_feature.ndim != 3 or text_feature.shape[-1] != self.text_input_dim:
                    raise ValueError(
                        f"PubMedBERT text_feature must have shape [B, T, {self.text_input_dim}], "
                        f"got {tuple(text_feature.shape)}"
                    )
                text_emb = self.text_embedding(text_feature)  # [bs,10,text_dim]
            else:
                if text_feature.ndim != 2 or text_feature.shape[1] != self.attribute_num_fields:
                    raise ValueError(
                        f"Attribute IDs must have shape [B, {self.attribute_num_fields}], "
                        f"got {tuple(text_feature.shape)}"
                    )
                text_ids = text_feature.to(dtype=torch.long)
                if text_ids.numel() and (
                    text_ids.min().item() < 0
                    or text_ids.max().item() >= self.attribute_num_embeddings
                ):
                    raise ValueError(
                        f"Attribute IDs must be in [0, {self.attribute_num_embeddings - 1}]"
                    )
                field_ids = torch.arange(
                    self.attribute_num_fields, device=text_ids.device, dtype=torch.long
                ).unsqueeze(0).expand(text_ids.shape[0], -1)
                text_emb = (
                    self.attribute_embedding(text_ids)
                    + self.text_field_embedding(field_ids)
                )
            if self.text_conditioning == 'legacy_pool':
                text_emb = F.adaptive_avg_pool1d(
                    text_emb.transpose(1, 2), n
                ).transpose(1, 2)  # [bs,n,text_dim]
            for blk in self.text_blocks:
                text_emb = blk(text_emb)
            if debug_enabled:
                print(f"[1] Text branch output: {text_emb.shape}")
            self._debug_tensor("stage1/text_emb", text_emb, debug_enabled)
        elif debug_enabled:
            print("[1] Text branch disabled (NO_TEXT)")

        # === Branch 2: Local Mesh Encoder ===
        encodings = []
        for i in range(n):
            encoding = self.encoder(faces[:,i],feats[:,i],centers[:,i],Fs[:,i],cordinates[:,i])
            encodings.append(encoding)
        mesh_emb = torch.stack(encodings,dim=1)  # [bs,32,768] (mesh_encoder_dim)
        local_mesh_feat = self.mesh_output_proj(mesh_emb)  # [bs,32,mesh_feat_dim]
        for blk in self.blocks:
            local_mesh_feat = blk(local_mesh_feat)
        if debug_enabled:
            print(f"[2] Mesh features: local={local_mesh_feat.shape}")
        self._debug_tensor("stage1/mesh_emb", mesh_emb, debug_enabled)
        self._debug_tensor("stage1/local_mesh_feat", local_mesh_feat, debug_enabled)

        # === Branch 3: Global PointNet Encoder ===
        global_points = rearrange(points,'b n p c -> b c (n p)')
        global_emb = self.global_encoder(global_points).unsqueeze(1).repeat(1,n,1)  # [bs,32,1024]
        for blk in self.global_blocks:
            global_emb = blk(global_emb)
        if debug_enabled:
            print(f"[3] PointNet features: global={global_emb.shape}")
        self._debug_tensor("stage1/global_points", global_points, debug_enabled)
        self._debug_tensor("stage1/global_emb", global_emb, debug_enabled)

        # === Feature Projection ===
        if self.use_text:
            text_emb = self.text_feat_proj(text_emb)  # [bs,32,text_dim]
            text_emb = self.text_feat_norm(text_emb)
        local_mesh_feat = self.mesh_feat_proj(local_mesh_feat)  # [bs,32,mesh_feat_dim]
        global_emb = self.pointnet_feat_proj(global_emb)  # [bs,32,global_dim]
        local_mesh_feat = self.mesh_feat_norm(local_mesh_feat)
        global_emb = self.pointnet_feat_norm(global_emb)
        if self.use_text:
            self._debug_tensor("stage1/text_proj+norm", text_emb, debug_enabled)
        self._debug_tensor("stage1/mesh_proj+norm", local_mesh_feat, debug_enabled)
        self._debug_tensor("stage1/pointnet_proj+norm", global_emb, debug_enabled)
        if tooth_indices is None:
            bs = local_mesh_feat.shape[0]
            tooth_indices = torch.arange(
                n, dtype=torch.long, device=local_mesh_feat.device
            ).unsqueeze(0).expand(bs, -1)
        else:
            tooth_indices = tooth_indices.to(device=local_mesh_feat.device, dtype=torch.long)

        # Position embeddings are injected here for all three Stage-1 branches:
        # 1) FDI semantic PE, 2) physical 3D sinusoidal PE.
        if self.use_text and self.text_conditioning == 'legacy_pool':
            text_emb = self.text_pos_pe(text_emb, tooth_indices)
        local_mesh_feat = self.mesh_pos_pe(local_mesh_feat, tooth_indices)
        global_emb = self.pointnet_pos_pe(global_emb, tooth_indices)
        if self.use_spatial_pe:
            centroid = centroid.to(device=local_mesh_feat.device)
            if self.use_text and self.text_conditioning == 'legacy_pool':
                text_emb = self.text_spatial_pe(centroids=centroid, x=text_emb)
            local_mesh_feat = self.mesh_spatial_pe(centroids=centroid, x=local_mesh_feat)
            global_emb = self.pointnet_spatial_pe(centroids=centroid, x=global_emb)
        if debug_enabled:
            text_shape = None if text_emb is None else text_emb.shape
            print(f"[4] After projection: text={text_shape}, mesh={local_mesh_feat.shape}, pointnet={global_emb.shape}")
        if self.use_text:
            self._debug_tensor("stage1/text_proj+pe", text_emb, debug_enabled)
        self._debug_tensor("stage1/mesh_proj+pe", local_mesh_feat, debug_enabled)
        self._debug_tensor("stage1/pointnet_proj+pe", global_emb, debug_enabled)

        # === Stage 1: Cross-Modal Attention ===
        text_fused = None
        routing_attention = None
        if self.use_text:
            if self.text_conditioning == 'legacy_pool':
                # Preserve the original FULL path exactly.
                text_from_mesh = self.text_cross_mesh(local_mesh_feat, text_emb)
                text_from_pointnet = self.text_cross_pointnet(global_emb, text_emb)
                text_fused = torch.cat([text_from_mesh, text_from_pointnet], dim=-1)
            else:
                geometry_query = torch.cat([local_mesh_feat, global_emb], dim=-1)
                text_fused, routing_attention = self.field_to_tooth_router(
                    text_emb,
                    geometry_query,
                    tooth_indices,
                )
                text_fused = self.text_pos_pe(text_fused, tooth_indices)
                if self.use_spatial_pe:
                    text_fused = self.text_spatial_pe(
                        centroids=centroid,
                        x=text_fused,
                    )

            mesh_from_text = self.mesh_cross_text(text_emb, local_mesh_feat)
            mesh_from_pointnet = self.mesh_cross_pointnet(global_emb, local_mesh_feat)
            mesh_fused = torch.cat([mesh_from_text, mesh_from_pointnet], dim=-1)

            pointnet_from_text = self.pointnet_cross_text(text_emb, global_emb)
            pointnet_from_mesh = self.pointnet_cross_mesh(local_mesh_feat, global_emb)
            pointnet_fused = torch.cat([pointnet_from_text, pointnet_from_mesh], dim=-1)
        else:
            # NO_TEXT retains native geometry, both position encodings, and
            # bidirectional Mesh <-> PointNet PCI without a text-derived path.
            mesh_from_pointnet = self.mesh_cross_pointnet(global_emb, local_mesh_feat)
            pointnet_from_mesh = self.pointnet_cross_mesh(local_mesh_feat, global_emb)
            mesh_fused = torch.cat([local_mesh_feat, mesh_from_pointnet], dim=-1)
            pointnet_fused = torch.cat([global_emb, pointnet_from_mesh], dim=-1)
        if debug_enabled:
            text_shape = None if text_fused is None else text_fused.shape
            print(f"[5] Cross-Attention: text={text_shape}, mesh={mesh_fused.shape}, pointnet={pointnet_fused.shape}")
        if self.use_text:
            self._debug_tensor("stage2/text_fused", text_fused, debug_enabled)
        self._debug_tensor("stage2/mesh_fused", mesh_fused, debug_enabled)
        self._debug_tensor("stage2/pointnet_fused", pointnet_fused, debug_enabled)

        # === Stage 2: Self-Attention ===
        text_enhanced = self.text_self(text_fused) if self.use_text else None
        mesh_enhanced = self.mesh_self(mesh_fused)  # [bs,32,2048]
        pointnet_enhanced = self.pointnet_self(pointnet_fused)  # [bs,32,2048]
        if debug_enabled:
            text_shape = None if text_enhanced is None else text_enhanced.shape
            print(f"[6] Self-Attention: text={text_shape}, mesh={mesh_enhanced.shape}, pointnet={pointnet_enhanced.shape}")
        if self.use_text:
            self._debug_tensor("stage3/text_enhanced", text_enhanced, debug_enabled)
        self._debug_tensor("stage3/mesh_enhanced", mesh_enhanced, debug_enabled)
        self._debug_tensor("stage3/pointnet_enhanced", pointnet_enhanced, debug_enabled)

        # === Stage 3: Final Fusion ===
        if self.use_text:
            final_feat = torch.cat([text_enhanced, mesh_enhanced, pointnet_enhanced], dim=-1)
        else:
            final_feat = torch.cat([mesh_enhanced, pointnet_enhanced], dim=-1)
        self._debug_tensor("stage4/final_feat_cat", final_feat, debug_enabled)
        final_feat = self.fusion_proj(final_feat)  # [bs,32,final_dim]
        self._debug_tensor("stage4/final_feat_proj", final_feat, debug_enabled)
        final_feat = self.fusion_ln(final_feat)
        self._debug_tensor("stage4/final_feat_ln", final_feat, debug_enabled)
        if debug_enabled:
            print(f"[7] Final fusion: {final_feat.shape}")

        # === Stage 4: Regression ===
        dofs = self.regressor(final_feat)  # [bs,32,9] - Direct MLP prediction
        self._debug_tensor("stage5/dofs", dofs, debug_enabled)
        if debug_enabled:
            print(f"[8] 6DoF output: {dofs.shape}")
            print(f"{'='*60}\n")

        if debug_enabled:
            self._debug_forward_count += 1

        # Intermediate features for contrastive learning (NCE).
        patient_feats = {
            'local_mesh_feat': local_mesh_feat,
            'global_pointcloud_feat': global_emb,
            'text_feat': (
                text_emb
                if self.use_text and self.text_conditioning == 'legacy_pool'
                else text_fused
            ) if self.use_text else None,
            'field_tokens': text_emb if self.use_text else None,
            'routing_attention': routing_attention,
            'fused_feat': final_feat,
        }
        return dofs.float(), patient_feats


@MODELS.register_module()
class SSMTResidualAdapter(nn.Module):
    """Frozen geometry-only SSMT plus a zero-initialized clinical adapter.

    A checkpoint for the strict ``text_representation=none`` SSMT is loaded
    through :meth:`load_geometry_checkpoint`.  Only the attribute encoder,
    field-to-tooth router, positional encodings, and residual head are trained.
    """

    def __init__(self, config):
        super().__init__()
        self.text_representation = 'attribute_embedding'
        self.text_conditioning = 'zero_init_residual_adapter'
        self.use_text = True
        configured_representation = str(
            getattr(config, 'text_representation', 'attribute_embedding')
        )
        if configured_representation != self.text_representation:
            raise ValueError(
                "SSMTResidualAdapter requires text_representation=attribute_embedding"
            )
        if hasattr(config, 'use_text') and not bool(config.use_text):
            raise ValueError("SSMTResidualAdapter requires use_text=True")

        # Build the exact strict NO_TEXT architecture so its checkpoint can be
        # loaded without silently skipping or reshaping any geometry parameter.
        geometry_config = copy.deepcopy(config)
        geometry_config.text_representation = 'none'
        geometry_config.use_text = False
        geometry_config.text_conditioning = 'legacy_pool'
        self.geometry_model = SSMT(geometry_config)
        self.geometry_model.requires_grad_(False)

        self.attribute_num_embeddings = int(
            getattr(config, 'attribute_num_embeddings', 33)
        )
        self.attribute_num_fields = int(getattr(config, 'attribute_num_fields', 10))
        if self.attribute_num_fields != 10:
            raise ValueError(
                "SSMTResidualAdapter anatomical routing currently requires 10 fields"
            )
        self.attribute_vocab_metadata = validate_attribute_vocab_file(
            getattr(config, 'attribute_vocab', None),
            expected_num_embeddings=self.attribute_num_embeddings,
            expected_num_fields=self.attribute_num_fields,
        )
        self.text_dim = int(getattr(config, 'adapter_text_dim', 256))
        text_depth = int(getattr(config, 'adapter_text_depth', 1))
        text_num_heads = int(getattr(config, 'adapter_text_num_heads', 8))
        routing_num_heads = int(getattr(config, 'routing_num_heads', text_num_heads))
        if self.text_dim % text_num_heads != 0:
            raise ValueError(
                f"adapter_text_dim ({self.text_dim}) must be divisible by "
                f"adapter_text_num_heads ({text_num_heads})"
            )

        self.attribute_embedding = nn.Embedding(
            self.attribute_num_embeddings,
            self.text_dim,
        )
        self.text_field_embedding = nn.Embedding(
            self.attribute_num_fields,
            self.text_dim,
        )
        self.attribute_blocks = nn.ModuleList([
            Block(self.text_dim, text_num_heads, qkv_bias=True)
            for _ in range(text_depth)
        ])
        self.attribute_norm = nn.LayerNorm(self.text_dim)

        slot_to_fdi = getattr(config, 'slot_to_fdi', DEFAULT_SLOT_TO_FDI)
        adapter_dropout = float(
            getattr(config, 'adapter_dropout', getattr(config, 'attn_dropout', 0.1))
        )
        self.field_to_tooth_router = FieldToToothRouter(
            field_dim=self.text_dim,
            geometry_dim=(
                self.geometry_model.mesh_feat_dim + self.geometry_model.global_dim
            ),
            num_heads=routing_num_heads,
            dropout=adapter_dropout,
            slot_to_fdi=slot_to_fdi,
            anatomical_bias_strength=float(
                getattr(config, 'routing_anatomical_bias_strength', 1.0)
            ),
        )
        self.text_pos_pe = FDISemanticPositionEmbedding(
            embed_dim=self.text_dim,
            slot_to_fdi=slot_to_fdi,
        )
        self.use_spatial_pe = bool(getattr(config, 'use_spatial_pe', True))
        self.text_spatial_pe = (
            SpatialSinusoidalPositionEmbedding(
                embed_dim=self.text_dim,
                num_frequencies=int(getattr(config, 'spatial_num_frequencies', 10)),
            )
            if self.use_spatial_pe else None
        )

        adapter_hidden_dim = int(getattr(config, 'adapter_hidden_dim', 256))
        adapter_input_dim = self.geometry_model.final_dim + self.text_dim
        self.residual_adapter = nn.Sequential(
            nn.LayerNorm(adapter_input_dim),
            nn.Linear(adapter_input_dim, adapter_hidden_dim),
            nn.GELU(),
            nn.Dropout(adapter_dropout),
            nn.Linear(adapter_hidden_dim, 9),
        )
        translation_scale = float(getattr(config, 'adapter_translation_scale', 0.1))
        rotation_scale = float(getattr(config, 'adapter_rotation_scale', 0.25))
        if translation_scale <= 0 or rotation_scale <= 0:
            raise ValueError("adapter residual scales must be positive")
        self.register_buffer(
            'residual_scale',
            torch.tensor(
                [translation_scale] * 3 + [rotation_scale] * 6,
                dtype=torch.float32,
            ),
            persistent=True,
        )
        self.register_buffer(
            'geometry_initialized',
            torch.tensor(False, dtype=torch.bool),
            persistent=True,
        )
        self.geometry_checkpoint = None
        # The last layer must remain exactly zero after every other module has
        # been initialized; this makes adapter-off equality testable at step 0.
        nn.init.zeros_(self.residual_adapter[-1].weight)
        nn.init.zeros_(self.residual_adapter[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        # Frozen BatchNorm/dropout state is part of the frozen predictor.
        self.geometry_model.eval()
        return self

    def load_geometry_checkpoint(self, checkpoint_path):
        if not checkpoint_path:
            raise ValueError("a strict NO_TEXT geometry checkpoint is required")
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(checkpoint_path)
        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location='cpu',
                weights_only=True,
                mmap=True,
            )
        except TypeError:
            # Compatibility with older PyTorch releases lacking mmap/weights_only.
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
        checkpoint_state = checkpoint.get('base_model', checkpoint)
        checkpoint_state = {
            key.removeprefix('module.'): value
            for key, value in checkpoint_state.items()
        }
        expected_state = self.geometry_model.state_dict()
        missing = sorted(set(expected_state) - set(checkpoint_state))
        unexpected = sorted(set(checkpoint_state) - set(expected_state))
        mismatched = sorted(
            key for key in set(expected_state) & set(checkpoint_state)
            if tuple(expected_state[key].shape) != tuple(checkpoint_state[key].shape)
        )
        if missing or unexpected or mismatched:
            raise ValueError(
                "geometry checkpoint is not a strict text_representation=none SSMT "
                f"checkpoint: missing={missing[:5]} unexpected={unexpected[:5]} "
                f"shape_mismatch={mismatched[:5]}"
            )
        self.geometry_model.load_state_dict(checkpoint_state, strict=True)
        self.geometry_model.requires_grad_(False)
        self.geometry_model.eval()
        self.geometry_initialized.fill_(True)
        self.geometry_checkpoint = os.path.abspath(checkpoint_path)
        return {
            'checkpoint': self.geometry_checkpoint,
            'loaded_tensors': len(checkpoint_state),
            'source_epoch': checkpoint.get('epoch'),
            'source_best_metrics': checkpoint.get('best_metrics'),
        }

    def parameter_metadata(self):
        named_parameters = list(self.named_parameters())
        attribute_parameters = (
            self.attribute_embedding.weight.numel()
            + self.text_field_embedding.weight.numel()
        )
        return {
            'text_representation': self.text_representation,
            'text_conditioning': self.text_conditioning,
            'total_parameters': sum(p.numel() for _, p in named_parameters),
            'trainable_parameters': sum(
                p.numel() for _, p in named_parameters if p.requires_grad
            ),
            'frozen_geometry_parameters': sum(
                p.numel() for p in self.geometry_model.parameters()
            ),
            'text_conditioned_parameters': sum(
                p.numel() for name, p in named_parameters
                if not name.startswith('geometry_model.')
            ),
            'attribute_num_embeddings': self.attribute_num_embeddings,
            'attribute_num_fields': self.attribute_num_fields,
            'attribute_category_embedding_parameters': (
                self.attribute_embedding.weight.numel()
            ),
            'attribute_field_embedding_parameters': (
                self.text_field_embedding.weight.numel()
            ),
            'attribute_input_parameters': attribute_parameters,
            'attribute_vocab': self.attribute_vocab_metadata,
            'geometry_checkpoint': self.geometry_checkpoint,
            'geometry_initialized': bool(self.geometry_initialized.item()),
            'zero_initialized_residual': True,
            'adapter_translation_scale': float(self.residual_scale[0].item()),
            'adapter_rotation_scale': float(self.residual_scale[3].item()),
        }

    def _encode_attributes(self, text_feature):
        if text_feature is None or text_feature.ndim != 2:
            shape = None if text_feature is None else tuple(text_feature.shape)
            raise ValueError(
                f"attribute IDs must have shape [B, {self.attribute_num_fields}], got {shape}"
            )
        if text_feature.shape[1] != self.attribute_num_fields:
            raise ValueError(
                f"attribute IDs must have shape [B, {self.attribute_num_fields}], "
                f"got {tuple(text_feature.shape)}"
            )
        text_ids = text_feature.to(dtype=torch.long)
        if text_ids.numel() and (
            text_ids.min().item() < 0
            or text_ids.max().item() >= self.attribute_num_embeddings
        ):
            raise ValueError(
                f"attribute IDs must be in [0, {self.attribute_num_embeddings - 1}]"
            )
        field_ids = torch.arange(
            self.attribute_num_fields,
            device=text_ids.device,
            dtype=torch.long,
        ).unsqueeze(0).expand(text_ids.shape[0], -1)
        field_tokens = (
            self.attribute_embedding(text_ids)
            + self.text_field_embedding(field_ids)
        )
        for block in self.attribute_blocks:
            field_tokens = block(field_tokens)
        return self.attribute_norm(field_tokens)

    def forward(
        self,
        faces,
        feats,
        centers,
        Fs,
        cordinates,
        centroid,
        points,
        text_feature,
        gt_6dof=None,
        tooth_indices=None,
    ):
        if self.training and not bool(self.geometry_initialized.item()):
            raise RuntimeError(
                "frozen geometry is not initialized; pass --init_geometry_ckpt "
                "with a strict original-split NO_TEXT checkpoint"
            )
        batch_size, num_teeth = faces.shape[:2]
        if tooth_indices is None:
            tooth_indices = torch.arange(
                num_teeth,
                dtype=torch.long,
                device=faces.device,
            ).unsqueeze(0).expand(batch_size, -1)
        else:
            tooth_indices = tooth_indices.to(device=faces.device, dtype=torch.long)

        # no_grad prevents activation storage and guarantees that optimization
        # cannot alter the frozen predictor even if a caller misconfigures it.
        with torch.no_grad():
            base_dofs, base_features = self.geometry_model(
                faces,
                feats,
                centers,
                Fs,
                cordinates,
                centroid,
                points,
                None,
                gt_6dof,
                tooth_indices,
            )

        field_tokens = self._encode_attributes(text_feature)
        geometry_query = torch.cat([
            base_features['local_mesh_feat'],
            base_features['global_pointcloud_feat'],
        ], dim=-1)
        text_context, routing_attention = self.field_to_tooth_router(
            field_tokens,
            geometry_query,
            tooth_indices,
        )
        text_context = self.text_pos_pe(text_context, tooth_indices)
        if self.text_spatial_pe is not None:
            text_context = self.text_spatial_pe(
                centroids=centroid,
                x=text_context,
            )

        adapter_input = torch.cat([
            base_features['fused_feat'],
            text_context,
        ], dim=-1)
        raw_delta = self.residual_adapter(adapter_input)
        residual_delta = torch.tanh(raw_delta.float()) * self.residual_scale
        outputs = base_dofs.float() + residual_delta
        patient_features = {
            'local_mesh_feat': base_features['local_mesh_feat'],
            'global_pointcloud_feat': base_features['global_pointcloud_feat'],
            'text_feat': text_context,
            'field_tokens': field_tokens,
            'routing_attention': routing_attention,
            'fused_feat': adapter_input,
            'base_dofs': base_dofs,
            'residual_delta': residual_delta,
        }
        return outputs.float(), patient_features
