import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
from torch import layer_norm, nn
import math



def get_torch_trans(heads=8, layers=1, channels=64):
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=channels, nhead=heads, dim_feedforward=64, activation="gelu"
    )
    return nn.TransformerEncoder(encoder_layer, num_layers=layers)

def get_linear_trans(heads=8,layers=1,channels=64,localheads=0,localwindow=0):

  return LinearAttentionTransformer(
        dim = channels,
        depth = layers,
        heads = heads,
        max_seq_len = 256,
        n_local_attn_heads = 0, 
        local_attn_window_size = 0,
    )

def Conv1d_with_init(in_channels, out_channels, kernel_size):
    layer = nn.Conv1d(in_channels, out_channels, kernel_size)
    nn.init.kaiming_normal_(layer.weight)
    return layer


class DiffusionEmbedding(nn.Module):
    def __init__(self, num_steps, embedding_dim=128, projection_dim=None):
        super().__init__()
        if projection_dim is None:
            projection_dim = embedding_dim
        self.register_buffer(
            "embedding",
            self._build_embedding(num_steps, embedding_dim / 2),
            persistent=False,
        )
        self.projection1 = nn.Linear(embedding_dim, projection_dim)
        self.projection2 = nn.Linear(projection_dim, projection_dim)

    def forward(self, diffusion_step):
        x = self.embedding[diffusion_step]
        x = self.projection1(x)
        x = F.silu(x)
        x = self.projection2(x)
        x = F.silu(x)
        return x

    def _build_embedding(self, num_steps, dim=64):
        steps = torch.arange(num_steps).unsqueeze(1)  # (T,1)
        frequencies = 10.0 ** (torch.arange(dim) / (dim - 1) * 4.0).unsqueeze(0)  # (1,dim)
        table = steps * frequencies  # (T,dim)
        table = torch.cat([torch.sin(table), torch.cos(table)], dim=1)  # (T,dim*2)
        return table

class diff_CSDI_xattn(nn.Module):
    def __init__(self, config, inputdim=2, kv_dim = 1):
        super().__init__()
        self.channels = config["channels"]

        self.diffusion_embedding = DiffusionEmbedding(
            num_steps=config["num_steps"],
            embedding_dim=config["diffusion_embedding_dim"],
        )

        self.input_projection = Conv1d_with_init(inputdim, self.channels, 1)
        self.output_projection1 = Conv1d_with_init(2*self.channels, 2*self.channels, 1)
        self.output_projection2 = Conv1d_with_init(2*self.channels, 1, 1)
        self.kv_projection = Conv1d_with_init(kv_dim, self.channels, 1)
        nn.init.zeros_(self.output_projection2.weight)

        if config['xattn']:
            self.residual_layers = nn.ModuleList(
            [
                ResidualBlock_XATTN(
                    side_dim=config["side_dim"],
                    channels=2* self.channels,
                    diffusion_embedding_dim=config["diffusion_embedding_dim"],
                    nheads=config["nheads"],
                    is_linear=config["is_linear"],
                )
                for _ in range(config["layers"])
            ]
        )
      

    def forward(self, x, cond_info, diffusion_step, kv):
        B, inputdim, K, L = x.shape

        x = x.reshape(B, inputdim, K * L)
        x = self.input_projection(x)
        x = F.relu(x)
        x = x.reshape(B, self.channels, K, L)

        diffusion_emb = self.diffusion_embedding(diffusion_step)
        
        kv_dim = kv.shape[1]
        kv = kv.reshape(B, kv_dim, K*L)
        kv = self.kv_projection(kv)
        kv = F.relu(kv)
        kv = kv.reshape(B, self.channels, K, L)
        
        x = torch.cat((x, kv), dim=1)

        skip = []
        for layer in self.residual_layers:
            x, skip_connection = layer(x, cond_info, diffusion_emb)
            skip.append(skip_connection)

        x = torch.sum(torch.stack(skip), dim=0) / math.sqrt(len(self.residual_layers))
        x = x.reshape(B, 2 * self.channels, K * L)
        x = self.output_projection1(x)  # (B,channel,K*L)
        x = F.relu(x)
        x = self.output_projection2(x)  # (B,1,K*L)
        x = x.reshape(B, K, L)
        return x

class ResidualBlock_XATTN(nn.Module):
    def __init__(self, side_dim, channels, diffusion_embedding_dim, nheads, is_linear=False):
        super().__init__()
        self.diffusion_projection = nn.Linear(diffusion_embedding_dim, channels)
        self.cond_projection = Conv1d_with_init(side_dim, 2 * channels, 1)
        self.mid_projection = Conv1d_with_init(channels, 2 * channels, 1)
        self.output_projection = Conv1d_with_init(channels, 2 * channels, 1)

        self.is_linear = is_linear
        if is_linear:
            self.time_layer = get_linear_trans(heads=nheads,layers=1,channels=channels)
            self.feature_layer = get_linear_trans(heads=nheads,layers=1,channels=channels)
        else:
            self.time_layer = get_torch_trans(heads=nheads, layers=1, channels=channels)
            self.feature_layer = get_torch_trans(heads=nheads, layers=1, channels=channels)
    
    def forward_time(self, y, base_shape):
        B, channel, K, L = base_shape
        if L == 1:
            return y
        y = y.reshape(B, channel, K, L).permute(0, 2, 1, 3).reshape(B * K, channel, L)

        if self.is_linear:
            y = self.time_layer(y.permute(0, 2, 1)).permute(0, 2, 1)
        else:
            y = self.time_layer(y.permute(2, 0, 1)).permute(1, 2, 0)
        y = y.reshape(B, K, channel, L).permute(0, 2, 1, 3).reshape(B, channel, K * L)
        return y


    def forward_feature(self, y, base_shape):
        B, channel, K, L = base_shape
        if K == 1:
            return y
        y = y.reshape(B, channel, K, L).permute(0, 3, 1, 2).reshape(B * L, channel, K)
        if self.is_linear:
            y = self.feature_layer(y.permute(0, 2, 1)).permute(0, 2, 1)
        else:
            y = self.feature_layer(y.permute(2, 0, 1)).permute(1, 2, 0)
        y = y.reshape(B, L, channel, K).permute(0, 2, 3, 1).reshape(B, channel, K * L)
        return y

    def forward(self, x, cond_info, diffusion_emb):
        B, channel, K, L = x.shape
        base_shape = x.shape
        x = x.reshape(B, channel, K * L)

        diffusion_emb = self.diffusion_projection(diffusion_emb).unsqueeze(-1)  # (B,channel,1)
        y = x + diffusion_emb

        
        y = self.forward_time(y, base_shape)
        y = self.forward_feature(y, base_shape)  # (B,channel,K*L)
        y = self.mid_projection(y)  # (B,2*channel,K*L)

        _, cond_dim, _, _ = cond_info.shape
        cond_info = cond_info.reshape(B, cond_dim, K * L)
        cond_info = self.cond_projection(cond_info)  # (B,2*channel,K*L)
        y = y + cond_info

        gate, filter = torch.chunk(y, 2, dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filter)  # (B,channel,K*L)
        y = self.output_projection(y)

        residual, skip = torch.chunk(y, 2, dim=1)
        x = x.reshape(base_shape)
        residual = residual.reshape(base_shape)
        skip = skip.reshape(base_shape)
        return (x + residual) / math.sqrt(2.0), skip


def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module

class StylizationBlock(nn.Module):

    def __init__(self, latent_dim, time_embed_dim, dropout):
        super().__init__()
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_embed_dim, 2 * latent_dim),
        )
        self.norm = nn.LayerNorm(latent_dim)
        self.out_layers = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(nn.Linear(latent_dim, latent_dim)),
        )

    def forward(self, h, emb):
        """
        h: B, T, D
        emb: B, D
        """
        # B, 1, 2D
        emb_out = self.emb_layers(emb).unsqueeze(1)
        # scale: B, 1, D / shift: B, 1, D
        scale, shift = torch.chunk(emb_out, 2, dim=2)
        h = self.norm(h) * (1 + scale) + shift
        h = self.out_layers(h)
        return h



def timestep_embedding(timesteps, dim, max_period=10000):
    """
    Create sinusoidal timestep embeddings.
    :param timesteps: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an [N x dim] Tensor of positional embeddings.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding

class FiLMLayer(nn.Module):
    """
    Feature-wise Linear Modulation layer.
    Takes a conditioning vector and computes scale and shift parameters.
    """
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.layer = nn.Sequential(
            nn.SiLU(),
            nn.Linear(input_dim, output_dim * 2)
        )

    def forward(self, x):
        x = self.layer(x)
        scale, shift = torch.chunk(x, 2, dim=-1)
        return scale.unsqueeze(1), shift.unsqueeze(1)




# =====================
# Diffusion Transformer for Gaze Imputation with Head & Wrists (with FiLM conditioning)
# =====================

class DiffusionTransformerGazeImputer(nn.Module):
    """
    Diffusion Transformer for head-assisted gaze imputation, conditioning on head and both wrists.
    Now with FiLM conditioning using a learned projection of the concatenated mean-pooled cond_info, head, and wrists.
    Inputs:
        - noisy_gaze: (B, L, K) - L sequence length, K gaze features
        - observed_gaze: (B, L, K)
        - head: (B, L, N) - N head features
        - wrist_left: (B, L, N) - N wrist features (optional)
        - wrist_right: (B, L, N) - N wrist features (optional)
        - cond_info: (B, L, M) - M condition features (side information)
        - diffusion_step: (B,) or (B, 1)
    """
    def __init__(self, config):
        super().__init__()
        
        self.hidden_dim = config["hidden_dim"]
        gaze_hidden_dim = 2 * self.hidden_dim
        
        self.gaze_dim = config["gaze_dim"]  # K
        self.motion_dim = config["motion_dim"]  # N
        self.lwrist_dim = config['lwrist_dim']
        self.rwrist_dim = config['rwrist_dim']
        self.cond_dim = config["cond_dim"]  # M 
        self.num_layers = config["layers"]
        self.nheads = config["nheads"]
        self.dropout = config.get("dropout", 0.1)
        
        # Project all inputs to same hidden dimension
        self.noise_proj = nn.Sequential(
            nn.Linear(self.gaze_dim, self.hidden_dim),
            nn.GELU()
        )
        self.gaze_proj = nn.Sequential(
            nn.Linear(self.gaze_dim, self.hidden_dim),
            nn.GELU()
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(self.cond_dim, self.hidden_dim),
            nn.GELU()
        )
        
        self.gaze_only = config['gaze_only']
        
        if not self.gaze_only:
            motion_hidden_dim = 2 * self.hidden_dim 
            self.wrist_dim = 0
            if self.lwrist_dim > 0:
                self.wrist_dim = self.lwrist_dim
                motion_hidden_dim += self.hidden_dim
            if self.rwrist_dim > 0:
                self.wrist_dim = self.rwrist_dim
                motion_hidden_dim += self.hidden_dim
            
            self.head_proj = nn.Sequential(
                nn.Linear(self.motion_dim, self.hidden_dim),
                nn.GELU()
            )
            
            if self.wrist_dim > 0:
                self.wrist_proj = nn.Sequential(
                    nn.Linear(self.wrist_dim, self.hidden_dim),
                    nn.GELU()
                )
        else:
            motion_hidden_dim = self.hidden_dim
                
        # For FiLM context
        # We'll concatenate mean pooled cond_info, head, wrist_left, wrist_right
        # Each is (B, L, D) -> mean over L -> (B, D)
        self.film = config['film']
        if self.film:
            film_context_dim = self.motion_dim
            if self.lwrist_dim > 0:
                film_context_dim += self.lwrist_dim
            if self.rwrist_dim > 0:
                film_context_dim += self.rwrist_dim
            self.film_context_proj = nn.Linear(film_context_dim, self.hidden_dim)  # Project to hidden_dim for FiLM
        
        # Diffusion embedding
        self.diffusion_embedding = DiffusionEmbedding(
            num_steps=config["num_steps"],
            embedding_dim=config["diffusion_embedding_dim"],
        )
        
        # Transformer decoder layers
        self.layers = nn.ModuleList([
            DiffusionTransformerDecoderLayer(
                hidden_dim=gaze_hidden_dim,
                motion_hidden_dim = motion_hidden_dim,
                nheads=self.nheads,
                dropout=self.dropout,
                diffusion_emb_dim = config["diffusion_embedding_dim"],
                film_dim=self.hidden_dim
            ) for _ in range(self.num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(gaze_hidden_dim, self.gaze_dim)
        nn.init.zeros_(self.output_proj.weight)

    def positional_encoding(self, seq_len, dim, device):
        """
        Create sinusoidal positional embeddings for a sequence.
        Returns (1, seq_len, dim)
        """
        position = torch.arange(seq_len, dtype=torch.float32, device=device).unsqueeze(1)  # (seq_len, 1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32, device=device) *
            -(math.log(10000.0) / dim)
        )  # (dim/2,)
        pe = torch.zeros(seq_len, dim, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1, seq_len, dim)

    def forward(self, noisy_gaze, observed_gaze, head, cond_info, diffusion_step, wrist_left=None, wrist_right=None):
        B, L, K = noisy_gaze.shape
        device = noisy_gaze.device
        
        # Project inputs to hidden dimension
        noisy = self.noise_proj(noisy_gaze)  # (B, L, H)
        obs = self.gaze_proj(observed_gaze)  # (B, L, H)
        cond = self.cond_proj(cond_info)  # (B, L, H)

        # Sinusoidal positional encoding
        pos_enc = self.positional_encoding(L, self.hidden_dim, device)  # (1, L, H)
        noisy = noisy + pos_enc
        obs = obs + pos_enc
        
        if not self.gaze_only:
            # Project head motion
            head_proj = self.head_proj(head)  # (B, L, H)
            head_proj = head_proj + pos_enc
            
            motion = [cond, head_proj]
            # Project wrist motions if provided
            lwrist_proj = None
            rwrist_proj = None
            if wrist_left is not None:
                lwrist_proj = self.wrist_proj(wrist_left) + pos_enc
                motion.append(lwrist_proj)
            if wrist_right is not None:
                rwrist_proj = self.wrist_proj(wrist_right) + pos_enc
                motion.append(rwrist_proj)
                
        else:
            motion = [cond]
        
        motion_cat = torch.cat(motion, dim=-1)
        
        # FiLM context: mean-pool and concatenate all context features
        if self.film:
            context_list = [head.mean(dim=1)]  # (B, D)
            if wrist_left is not None:
                context_list.append(wrist_left.mean(dim=1))
            if wrist_right is not None:
                context_list.append(wrist_right.mean(dim=1))
            film_context = torch.cat(context_list, dim=-1)  # (B, film_context_dim)
            film_context = self.film_context_proj(film_context)  # (B, hidden_dim)
        else:
            film_context = None
        
        # Get diffusion embedding
        diffusion_emb = self.diffusion_embedding(diffusion_step)  # (B, D)
        
        # Pass through transformer layers
        x = torch.cat([noisy, obs], dim=-1)
        for layer in self.layers:
            x = layer(x, motion_cat, diffusion_emb, film_context)
        
        # Output projection
        x = self.output_proj(x)  # (B, L, K)
        return x


class DiffusionTransformerGazeGenerator(nn.Module):
    """
    Diffusion Transformer for head-assisted gaze generation, conditioning on head and both wrists.
    Now with FiLM conditioning using a learned projection of the concatenated mean-pooled head, and wrists.
    Inputs:
        - noisy_gaze: (B, L, K) - L sequence length, K gaze features
        - head: (B, L, N) - N head features
        - wrist_left: (B, L, N) - N wrist features (optional)
        - wrist_right: (B, L, N) - N wrist features (optional)
        - diffusion_step: (B,) or (B, 1)
    """
    def __init__(self, config):
        super().__init__()
        
        self.hidden_dim = config["hidden_dim"]
        gaze_hidden_dim = self.hidden_dim
        motion_hidden_dim = self.hidden_dim 
        self.gaze_dim = config["gaze_dim"]  # K
        self.motion_dim = config["motion_dim"]  # N
        self.lwrist_dim = config['lwrist_dim']
        self.rwrist_dim = config['rwrist_dim']
        self.wrist_dim = 0
        if self.lwrist_dim > 0:
            self.wrist_dim = self.lwrist_dim
            motion_hidden_dim += self.hidden_dim
        if self.rwrist_dim > 0:
            self.wrist_dim = self.rwrist_dim
            motion_hidden_dim += self.hidden_dim
        self.num_layers = config["layers"]
        self.nheads = config["nheads"]
        self.dropout = config.get("dropout", 0.1)
        
        # Project all inputs to same hidden dimension
        self.noise_proj = nn.Sequential(
            nn.Linear(self.gaze_dim, self.hidden_dim),
            nn.GELU()
        )

        self.head_proj = nn.Sequential(
            nn.Linear(self.motion_dim, self.hidden_dim),
            nn.GELU()
        )

        
        if self.wrist_dim > 0:
            self.wrist_proj = nn.Sequential(
                nn.Linear(self.wrist_dim, self.hidden_dim),
                nn.GELU()
            )
        # For FiLM context
        # We'll concatenate mean pooled cond_info, head, wrist_left, wrist_right
        # Each is (B, L, D) -> mean over L -> (B, D)
        film_context_dim = self.motion_dim
        if self.lwrist_dim > 0:
            film_context_dim += self.lwrist_dim
        if self.rwrist_dim > 0:
            film_context_dim += self.rwrist_dim
        self.film_context_proj = nn.Linear(film_context_dim, self.hidden_dim)  # Project to hidden_dim for FiLM
        
        # Diffusion embedding
        self.diffusion_embedding = DiffusionEmbedding(
            num_steps=config["num_steps"],
            embedding_dim=config["diffusion_embedding_dim"],
        )
        
        # Transformer decoder layers
        self.layers = nn.ModuleList([
            DiffusionTransformerDecoderLayer(
                hidden_dim=gaze_hidden_dim,
                motion_hidden_dim = motion_hidden_dim,
                nheads=self.nheads,
                dropout=self.dropout,
                diffusion_emb_dim = config["diffusion_embedding_dim"],
                film_dim=self.hidden_dim
            ) for _ in range(self.num_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(gaze_hidden_dim, self.gaze_dim)
        nn.init.zeros_(self.output_proj.weight)

    def positional_encoding(self, seq_len, dim, device):
        """
        Create sinusoidal positional embeddings for a sequence.
        Returns (1, seq_len, dim)
        """
        position = torch.arange(seq_len, dtype=torch.float32, device=device).unsqueeze(1)  # (seq_len, 1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32, device=device) *
            -(math.log(10000.0) / dim)
        )  # (dim/2,)
        pe = torch.zeros(seq_len, dim, device=device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)  # (1, seq_len, dim)

    def forward(self, noisy_gaze, head, diffusion_step, wrist_left=None, wrist_right=None):
        B, L, K = noisy_gaze.shape
        device = noisy_gaze.device
        
        # Project inputs to hidden dimension
        noisy = self.noise_proj(noisy_gaze)  # (B, L, H)


        # Sinusoidal positional encoding
        pos_enc = self.positional_encoding(L, self.hidden_dim, device)  # (1, L, H)
        noisy = noisy + pos_enc
        
        # Project head motion
        head_proj = self.head_proj(head)  # (B, L, H)
        head_proj = head_proj + pos_enc
        
        motion = [head_proj]
        # Project wrist motions if provided
        lwrist_proj = None
        rwrist_proj = None
        if wrist_left is not None:
            lwrist_proj = self.wrist_proj(wrist_left) + pos_enc
            motion.append(lwrist_proj)
        if wrist_right is not None:
            rwrist_proj = self.wrist_proj(wrist_right) + pos_enc
            motion.append(rwrist_proj)
        
        motion_cat = torch.cat(motion, dim=-1)
        
        # FiLM context: mean-pool and concatenate all context features
        context_list = [head.mean(dim=1)]  # (B, D)
        if wrist_left is not None:
            context_list.append(wrist_left.mean(dim=1))
        if wrist_right is not None:
            context_list.append(wrist_right.mean(dim=1))
        film_context = torch.cat(context_list, dim=-1)  # (B, film_context_dim)
        film_context = self.film_context_proj(film_context)  # (B, hidden_dim)
        
        # Get diffusion embedding
        diffusion_emb = self.diffusion_embedding(diffusion_step)  # (B, D)
        
        # Pass through transformer layers
        x = noisy
        for layer in self.layers:
            x = layer(x, motion_cat, diffusion_emb, film_context)
        
        # Output projection
        x = self.output_proj(x)  # (B, L, K)
        return x

class DiffusionTransformerDecoderLayer(nn.Module):
    """
    One layer of the diffusion transformer decoder with multi-source cross-attention and FiLM conditioning.
    """
    def __init__(self, hidden_dim, motion_hidden_dim, nheads, dropout, diffusion_emb_dim, film_dim):
        super().__init__()
        # Self-attention
        self.self_attn = nn.MultiheadAttention(hidden_dim, nheads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        
        # Cross-attention motion
        self.cross_attn_head = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=nheads,
            dropout=dropout,
            batch_first=True,
            kdim=motion_hidden_dim,
            vdim=motion_hidden_dim
        )
        self.norm_query = nn.LayerNorm(hidden_dim)  # For query (x)
        self.norm_motion = nn.LayerNorm(motion_hidden_dim)  # For key/value (motion)
        self.diff_proj = nn.Linear(diffusion_emb_dim, hidden_dim)
        
        # Feedforward
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.Dropout(dropout)
        )
        self.norm4 = nn.LayerNorm(hidden_dim)
        
        # FiLM block
        self.film = StylizationBlock(hidden_dim, film_dim, dropout)
        
    def forward(self, x, motion, diffusion_emb, film_context = None):
        diffusion_emb = self.diff_proj(diffusion_emb)
        x = x + diffusion_emb.unsqueeze(1)
        # Self-attention
        x2 = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + x2
        
        # Cross-attention to motion
        x2 = self.cross_attn_head(
            self.norm_query(x),  # Query: (B, L, hidden_dim)
            self.norm_motion(motion),  # Key: (B, L, motion_hidden_dim)
            self.norm_motion(motion)  # Value: (B, L, motion_hidden_dim)
        )[0]
        x = x + x2
        
        # Feedforward
        x2 = self.ffn(self.norm4(x))
        x = x + x2
        
        # FiLM conditioning
        if film_context is not None:
            x = x + self.film(x, film_context)
        
        return x



    
