"""
FlareCast - Dual-Stream LSTM with Cross-Attention for Solar Flare Prediction
Architecture:
    Stream 1: SoLEXS (Soft X-ray) → LSTM Encoder
    Stream 2: HEL1OS (Hard X-ray) → LSTM Encoder
    Fusion: Cross-Attention (learns Neupert effect temporal lag)
    Heads: Classification (B/C/M/X) + Lead-Time Regression
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance (Lin et al., 2017).
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    gamma=2 down-weights easy B-class examples, focuses on hard M/X boundary.
    """
    def __init__(self, alpha=None, gamma=2.0, n_classes=4):
        super().__init__()
        self.gamma = gamma
        if alpha is None:
            # Default weights: B and quiet are down-weighted, M/X are up-weighted
            self.alpha = torch.tensor([0.5, 1.0, 2.0, 4.0], dtype=torch.float32)
        else:
            self.alpha = torch.tensor(alpha, dtype=torch.float32)
        self.n_classes = n_classes
    
    def forward(self, inputs, targets):
        """
        Args:
            inputs: (batch, n_classes) raw logits
            targets: (batch,) integer class labels
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)  # p_t = probability of correct class
        
        # Get alpha for each sample
        alpha = self.alpha.to(inputs.device)
        at = alpha[targets]
        
        focal_loss = at * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class CrossAttention(nn.Module):
    """
    Cross-Attention layer: SoLEXS attends to HEL1OS.
    
    This learns the temporal relationship between hard and soft X-rays.
    Query = SoLEXS hidden states (what soft X-rays are "looking for")
    Key/Value = HEL1OS hidden states (what hard X-rays "offer")
    
    The attention weights reveal the temporal lag (Neupert effect).
    """
    def __init__(self, hidden_size, n_heads=4):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads
        assert hidden_size % n_heads == 0, "hidden_size must be divisible by n_heads"
        
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, query_seq, key_value_seq):
        """
        Args:
            query_seq: (batch, seq_len, hidden) — SoLEXS LSTM outputs
            key_value_seq: (batch, seq_len, hidden) — HEL1OS LSTM outputs
        
        Returns:
            fused: (batch, seq_len, hidden) — Cross-attended features
            attn_weights: (batch, n_heads, seq_len, seq_len) — Attention map
        """
        batch_size, seq_len, _ = query_seq.shape
        
        Q = self.query(query_seq).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.key(key_value_seq).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.value(key_value_seq).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scale = self.head_dim ** 0.5
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        attn_output = self.out_proj(attn_output)
        
        # Residual + LayerNorm
        fused = self.layer_norm(query_seq + attn_output)
        
        return fused, attn_weights


class TemporalAttention(nn.Module):
    """
    Self-attention over time steps to compute feature attribution.
    Tells us WHICH time steps the model considers most important.
    """
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )
    
    def forward(self, lstm_output):
        """
        Args:
            lstm_output: (batch, seq_len, hidden)
        Returns:
            context: (batch, hidden) — weighted sum
            weights: (batch, seq_len) — temporal attention weights
        """
        scores = self.attn(lstm_output).squeeze(-1)  # (batch, seq_len)
        weights = F.softmax(scores, dim=1)            # (batch, seq_len)
        context = torch.bmm(weights.unsqueeze(1), lstm_output).squeeze(1)  # (batch, hidden)
        return context, weights


class FlareCastModel(nn.Module):
    """
    FlareCast: Dual-Stream LSTM + Cross-Attention for Solar Flare Prediction.
    
    Architecture:
        Input:
            soft_xray: (batch, seq_len, 1) — SoLEXS channel
            hard_xray: (batch, seq_len, 1) — HEL1OS channel
        
        Stream 1: LSTM on soft_xray → hidden states
        Stream 2: LSTM on hard_xray → hidden states
        Fusion: Cross-attention (soft attends to hard → learns Neupert lag)
        Pooling: Temporal attention → single context vector
        
        Output Heads:
            - Classification: B/C/M/X (4-class softmax)
            - Lead-time regression: minutes to peak
    """
    def __init__(self, input_size=1, hidden_size=64, n_lstm_layers=2,
                 n_classes=4, n_attn_heads=4, dropout=0.2):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.n_classes = n_classes
        
        # Stream 1: SoLEXS LSTM encoder
        self.lstm_soft = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=n_lstm_layers,
            batch_first=True,
            dropout=dropout if n_lstm_layers > 1 else 0,
            bidirectional=False
        )
        
        # Stream 2: HEL1OS LSTM encoder
        self.lstm_hard = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=n_lstm_layers,
            batch_first=True,
            dropout=dropout if n_lstm_layers > 1 else 0,
            bidirectional=False
        )
        
        # Cross-attention: soft X-ray queries, hard X-ray keys/values
        self.cross_attention = CrossAttention(hidden_size, n_heads=n_attn_heads)
        
        # Temporal attention for pooling
        self.temporal_attention = TemporalAttention(hidden_size)
        
        # Classification head (B/C/M/X)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, n_classes)
        )
        
        # Lead-time regression head
        self.lead_time_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1)
        )
        
        # Dropout for MC Dropout inference
        self.mc_dropout = nn.Dropout(dropout)
    
    def forward(self, soft_xray, hard_xray, return_attention=False):
        """
        Forward pass.
        
        Args:
            soft_xray: (batch, seq_len) or (batch, seq_len, 1)
            hard_xray: (batch, seq_len) or (batch, seq_len, 1)
            return_attention: if True, also return attention weights
        
        Returns:
            class_logits: (batch, n_classes)
            lead_time: (batch, 1)
            [optional] cross_attn_weights: (batch, n_heads, seq_len, seq_len)
            [optional] temporal_attn_weights: (batch, seq_len)
        """
        # Ensure 3D input
        if soft_xray.dim() == 2:
            soft_xray = soft_xray.unsqueeze(-1)
        if hard_xray.dim() == 2:
            hard_xray = hard_xray.unsqueeze(-1)
        
        # Encode both streams
        soft_hidden, _ = self.lstm_soft(soft_xray)   # (batch, seq_len, hidden)
        hard_hidden, _ = self.lstm_hard(hard_xray)   # (batch, seq_len, hidden)
        
        # Cross-attention: soft attends to hard (learns the Neupert lag)
        fused, cross_attn_weights = self.cross_attention(soft_hidden, hard_hidden)
        
        # MC Dropout (active during both train and MC inference)
        fused = self.mc_dropout(fused)
        
        # Temporal attention pooling
        context, temporal_attn_weights = self.temporal_attention(fused)
        
        # Classification head
        class_logits = self.classifier(context)  # (batch, n_classes)
        
        # Lead-time head
        lead_time = self.lead_time_head(context)  # (batch, 1)
        lead_time = F.relu(lead_time)  # Lead time must be non-negative
        
        if return_attention:
            return class_logits, lead_time, cross_attn_weights, temporal_attn_weights
        
        return class_logits, lead_time
    
    def predict_with_uncertainty(self, soft_xray, hard_xray, n_passes=50):
        """
        Monte Carlo Dropout inference for uncertainty quantification.
        
        Runs n_passes forward passes with dropout active.
        Returns mean prediction and confidence intervals.
        """
        self.train()  # Keep dropout active
        
        all_probs = []
        all_lead_times = []
        all_cross_attn = []
        all_temp_attn = []
        
        with torch.no_grad():
            for _ in range(n_passes):
                logits, lead_time, cross_attn, temp_attn = self.forward(
                    soft_xray, hard_xray, return_attention=True
                )
                probs = F.softmax(logits, dim=-1)
                all_probs.append(probs.cpu().numpy())
                all_lead_times.append(lead_time.cpu().numpy())
                all_cross_attn.append(cross_attn.cpu().numpy())
                all_temp_attn.append(temp_attn.cpu().numpy())
        
        self.eval()
        
        probs_array = np.stack(all_probs, axis=0)      # (n_passes, batch, n_classes)
        lead_array = np.stack(all_lead_times, axis=0)   # (n_passes, batch, 1)
        
        result = {
            'class_probs_mean': probs_array.mean(axis=0),           # (batch, n_classes)
            'class_probs_std': probs_array.std(axis=0),             # (batch, n_classes)
            'predicted_class': probs_array.mean(axis=0).argmax(axis=-1),  # (batch,)
            'confidence': probs_array.mean(axis=0).max(axis=-1),    # (batch,)
            'lead_time_mean': lead_array.mean(axis=0).squeeze(-1),  # (batch,)
            'lead_time_std': lead_array.std(axis=0).squeeze(-1),    # (batch,)
            'cross_attn_mean': np.stack(all_cross_attn).mean(axis=0),
            'temporal_attn_mean': np.stack(all_temp_attn).mean(axis=0),
        }
        
        return result


class FlareDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for flare prediction samples."""
    
    def __init__(self, samples: list):
        self.samples = samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            'soft_xray': torch.tensor(s['soft_xray'], dtype=torch.float32),
            'hard_xray': torch.tensor(s['hard_xray'], dtype=torch.float32),
            'label': torch.tensor(s['label'], dtype=torch.long),
            'lead_time': torch.tensor(s['lead_time_min'], dtype=torch.float32),
            'is_flare': s['is_flare'],
        }


def get_model(hidden_size=64, n_classes=4, dropout=0.2, device='cpu'):
    """Create and return the FlareCast model."""
    model = FlareCastModel(
        input_size=1,
        hidden_size=hidden_size,
        n_lstm_layers=2,
        n_classes=n_classes,
        n_attn_heads=4,
        dropout=dropout
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[FlareCast] Model created: {n_params:,} parameters")
    print(f"  Hidden size: {hidden_size}, LSTM layers: 2, Attention heads: 4")
    print(f"  Device: {device}")
    
    return model
