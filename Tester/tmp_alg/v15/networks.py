# v15/networks.py
"""
networks.py ─ 제출용 네트워크 모듈
--------------------------------
• ManagerNetwork, WorkerNetwork 두 클래스만 포함

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Optional

# PyG 관련
from torch_geometric.nn import AttentionalAggregation, global_mean_pool
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_batch

# ──────────────────────────────────────────────────────────────────
# 1)  ManagerNetwork  ← **학습 코드 블록 그대로 복사** 하세요
# ──────────────────────────────────────────────────────────────────


class ManagerNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 4, num_layers: int = 2, nhead: int = 4):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_embed = nn.Embedding(action_dim, 32)

        self.input_proj = nn.Linear(state_dim + 32, 128)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=nhead,
            dim_feedforward=256,
            batch_first=True,
            activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.actor_head = nn.Linear(128, action_dim)
        self.critic_head = nn.Linear(128, 1)

    def forward(self, state: torch.Tensor, prev_action_idx: torch.LongTensor):
        """
        Args:
            state: [B, state_dim]
            prev_action_idx: [B]
        Returns:
            logits: [B, action_dim]
            value:  [B]
        """
        a_emb = self.action_embed(prev_action_idx)            # [B, 32]
        x = torch.cat([state, a_emb], dim=-1)                 # [B, state_dim + 32]
        x = self.input_proj(x).unsqueeze(1)                   # [B, 1, 128]

        encoded = self.encoder(x)                             # [B, 1, 128]
        h = encoded.squeeze(1)                                # [B, 128]

        logits = self.actor_head(h)                           # [B, action_dim]
        value  = self.critic_head(h).squeeze(-1)              # [B]
        return logits, value



# ──────────────────────────────────────────────────────────────────
# 2)  WorkerNetwork  ← **학습 코드 블록 그대로 복사** 하세요
# ──────────────────────────────────────────────────────────────────

class WorkerNetwork(nn.Module):
    """[v15] 행동 공간 재설계가 적용된 Worker 신경망 (슬롯 예측 기능 제거)"""
    def __init__(self, node_feature_size: int, global_feature_size: int, max_cars: int, num_nodes: int, gnn_embed_dim: int = 128):
        super().__init__()
        embed_dim = gnn_embed_dim


        # 1) 입력 프로젝션 및 인코딩
        self.node_input_proj = nn.Linear(node_feature_size, embed_dim)
        self.pos_enc = nn.Embedding(num_nodes, embed_dim)

        # 2) Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=4, dim_feedforward=embed_dim * 4,
            dropout=0.1, activation='gelu', batch_first=True, norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)

        # 3) 그래프 풀링
        self.att_pool = AttentionalAggregation(
            gate_nn=nn.Sequential(
                nn.Linear(embed_dim, embed_dim // 2), nn.ReLU(), nn.Linear(embed_dim // 2, 1)
            )
        )

        # 4) Return-to-Go 임베딩
        self.return_embedding = nn.Linear(1, embed_dim)

        # 5) MLP
        mlp_input_dim = embed_dim * 3 + global_feature_size
        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, 512), nn.GELU(),
            nn.Linear(512, 256), nn.GELU()
        )

        # 6) 행동 및 가치 출력 헤드
        self.actor_type_head     = nn.Linear(256, 5)
        self.actor_load_head     = nn.Linear(256, max_cars)
        self.actor_unload_head   = nn.Linear(256, max_cars)
        self.actor_relocate_head = nn.Linear(256, max_cars)
        # [!! 주요 변경 !!] 슬롯 예측을 위한 헤드를 완전히 제거합니다.
        self.critic_head         = nn.Linear(256, 1)


    def forward(self, data, target_return: Optional[torch.Tensor] = None):
        if target_return is None:
            device = data.x.device
            target_return = torch.zeros(data.num_graphs, 1, device=device)
        else:
            device = target_return.device

        x, batch = data.x.to(device), data.batch.to(device)

        # 1) ~ 6) 그래프 임베딩 과정 (기존과 동일)
        h = self.node_input_proj(x)
        h_dense, real_nodes_mask = to_dense_batch(h, batch)
        max_num_nodes = h_dense.size(1)
        pos_idx = torch.arange(max_num_nodes, device=device).unsqueeze(0).expand(h_dense.size(0), -1)
        pos_emb = self.pos_enc(pos_idx)
        h_dense = h_dense + pos_emb
        attn_mask = ~real_nodes_mask
        transformer_out = self.transformer_encoder(h_dense, src_key_padding_mask=attn_mask)
        transformer_out_flat = transformer_out[real_nodes_mask]
        graph_mean = global_mean_pool(transformer_out_flat, batch)
        graph_att  = self.att_pool(transformer_out_flat, batch)
        graph_emb  = torch.cat([graph_mean, graph_att], dim=1)

        # 7) Return-to-Go 임베딩
        if target_return.dim() == 1:
            target_return = target_return.unsqueeze(-1)
        rtg_emb = self.return_embedding(target_return)

        # 8) 최종 결합 및 MLP
        combined = torch.cat([graph_emb, data.global_features.to(device), rtg_emb], dim=1)
        feats = self.mlp(combined)

        # 9) 출력 헤드
        type_logits     = self.actor_type_head(feats)
        load_logits     = self.actor_load_head(feats)
        unload_logits   = self.actor_unload_head(feats)
        relocate_logits = self.actor_relocate_head(feats)
        value           = self.critic_head(feats).squeeze(-1)

        # [!! 주요 변경 !!] 반환 값에서 slot_logits를 제거합니다.
        return type_logits, load_logits, unload_logits, relocate_logits, value



# (선택) 아래처럼 *__all__* 을 지정해 두면 import 할 때 깔끔합니다.
__all__ = ["ManagerNetwork", "WorkerNetwork"]
