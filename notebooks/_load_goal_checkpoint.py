"""Restore the goal-conditioned model used by the visualization notebooks."""

import _paths as paths

# ============================================================
# COMPLETE CHECKPOINT LOADER
# GOAL-CONDITIONED GRAPH TRANSFORMER
#
# RUN THIS CELL BEFORE THE ATTENTION VIDEO CELL
# ============================================================

import os
import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. DEVICE
# ============================================================

# Keep CPU because your attention-video code currently creates
# the graph tensors on CPU.
DEVICE = torch.device("cpu")

print("=" * 80)
print("LOADING GOAL-CONDITIONED GRAPH TRANSFORMER")
print("=" * 80)

print("\nDevice:", DEVICE)


# ============================================================
# 2. CHECKPOINT PATH
# ============================================================

CHECKPOINT_FILE = (
    paths.CHECKPOINT_FILE
)

print("\nCheckpoint:")
print(CHECKPOINT_FILE)

print(
    "\nExists:",
    os.path.isfile(CHECKPOINT_FILE)
)


if not os.path.isfile(
    CHECKPOINT_FILE
):
    raise FileNotFoundError(
        "\nCheckpoint not found:\n"
        + CHECKPOINT_FILE
    )


# ============================================================
# 3. EXACT MODEL CONFIGURATION
# ============================================================

INPUT_DIM = 24

HIDDEN_DIM = 64

NUM_HEADS = 4

NUM_LAYERS = 3

RELATION_DIM = 13

FF_DIM = 128

DROPOUT = 0.1

NUM_GOALS = 9

GOAL_EMBED_DIM = 16

OUTPUT_DIM = 7


print("\nModel configuration:")
print("  Input dim       :", INPUT_DIM)
print("  Hidden dim      :", HIDDEN_DIM)
print("  Attention heads :", NUM_HEADS)
print("  Head dim        :", HIDDEN_DIM // NUM_HEADS)
print("  Layers          :", NUM_LAYERS)
print("  Relation dim    :", RELATION_DIM)
print("  FF dim          :", FF_DIM)
print("  Dropout         :", DROPOUT)
print("  Goals           :", NUM_GOALS)
print("  Goal embed dim  :", GOAL_EMBED_DIM)
print("  Output dim      :", OUTPUT_DIM)


# ============================================================
# 4. LOAD CHECKPOINT
# ============================================================

checkpoint = torch.load(
    CHECKPOINT_FILE,
    map_location="cpu",
    weights_only=False
)


print("\nCheckpoint loaded.")

print("\nCheckpoint keys:")

for key in checkpoint.keys():
    print(" ", key)


if "best_val_mse" in checkpoint:

    print(
        "\nBest validation MSE:",
        checkpoint["best_val_mse"]
    )


if "config" in checkpoint:

    print("\nStored config:")

    print(
        checkpoint["config"]
    )


# ============================================================
# 5. NORMALIZATION FROM TRAINING
# ============================================================

feature_mean = checkpoint[
    "feature_mean"
]

feature_std = checkpoint[
    "feature_std"
]


# ============================================================
# 6. GOAL-CONDITIONED MULTI-HEAD GRAPH ATTENTION
# ============================================================

class GoalConditionedGraphMultiHeadAttention(
    nn.Module
):

    def __init__(
        self,
        hidden_dim,
        num_heads,
        relation_dim,
        goal_embed_dim
    ):

        super().__init__()


        assert (
            hidden_dim % num_heads
            == 0
        )


        self.hidden_dim = (
            hidden_dim
        )

        self.num_heads = (
            num_heads
        )

        self.head_dim = (
            hidden_dim
            // num_heads
        )


        # ====================================================
        # QUERY
        # ====================================================

        self.W_q = nn.Linear(

            hidden_dim,

            hidden_dim,

            bias=False
        )


        # ====================================================
        # KEY
        # ====================================================

        self.W_k = nn.Linear(

            hidden_dim,

            hidden_dim,

            bias=False
        )


        # ====================================================
        # VALUE
        # ====================================================

        self.W_v = nn.Linear(

            hidden_dim,

            hidden_dim,

            bias=False
        )


        # ====================================================
        # RELATION BIAS
        #
        # 13 relation features
        # -> 4 attention-head biases
        # ====================================================

        self.relation_encoder = nn.Linear(

            relation_dim,

            num_heads,

            bias=False
        )


        # ====================================================
        # GOAL-CONDITIONED EDGE BIAS
        #
        # source = 64
        # target = 64
        # goal   = 16
        #
        # total  = 144
        #
        # -> 4 head-specific biases
        # ====================================================

        self.goal_edge_encoder = nn.Linear(

            hidden_dim
            + hidden_dim
            + goal_embed_dim,

            num_heads,

            bias=False
        )


        # ====================================================
        # OUTPUT PROJECTION
        # ====================================================

        self.out_projection = nn.Linear(

            hidden_dim,

            hidden_dim
        )


    def forward(

        self,

        x,

        edge_index,

        edge_attr,

        goal_embeddings,

        return_attention=False

    ):


        num_nodes = (
            x.size(0)
        )


        # ====================================================
        # Q K V
        # ====================================================

        q = self.W_q(
            x
        )

        k = self.W_k(
            x
        )

        v = self.W_v(
            x
        )


        # ====================================================
        # SPLIT 64 DIMS INTO 4 HEADS
        #
        # [N, 64]
        #
        # becomes
        #
        # [N, 4, 16]
        # ====================================================

        q = q.view(

            num_nodes,

            self.num_heads,

            self.head_dim
        )


        k = k.view(

            num_nodes,

            self.num_heads,

            self.head_dim
        )


        v = v.view(

            num_nodes,

            self.num_heads,

            self.head_dim
        )


        # ====================================================
        # GRAPH EDGE SOURCE AND TARGET
        # ====================================================

        source = (
            edge_index[0]
        )

        target = (
            edge_index[1]
        )


        q_target = (
            q[target]
        )

        k_source = (
            k[source]
        )

        v_source = (
            v[source]
        )


        # ====================================================
        # STANDARD ATTENTION
        #
        # Q_target dot K_source
        # ---------------------
        #       sqrt(16)
        # ====================================================

        scores = (

            q_target
            *
            k_source

        ).sum(
            dim=-1
        )


        scores = (

            scores
            /
            math.sqrt(
                self.head_dim
            )
        )


        # ====================================================
        # RELATION BIAS
        # ====================================================

        relation_bias = (
            self.relation_encoder(
                edge_attr
            )
        )


        # ====================================================
        # GOAL-CONDITIONED BIAS
        # ====================================================

        source_x = (
            x[source]
        )

        target_x = (
            x[target]
        )


        # Goal embedding corresponding to source edge
        edge_goal_embeddings = (

            goal_embeddings[
                source
            ]
        )


        edge_goal_input = torch.cat(

            [

                source_x,

                target_x,

                edge_goal_embeddings

            ],

            dim=-1
        )


        goal_bias = (
            self.goal_edge_encoder(
                edge_goal_input
            )
        )


        # ====================================================
        # FINAL ATTENTION LOGIT
        #
        # QK/sqrt(d)
        # +
        # relation bias
        # +
        # goal bias
        # ====================================================

        scores = (

            scores

            + relation_bias

            + goal_bias
        )


        # ====================================================
        # SOFTMAX OVER INCOMING EDGES
        # ====================================================

        attention = torch.zeros_like(
            scores
        )


        for node in range(
            num_nodes
        ):

            mask = (
                target == node
            )


            if mask.any():

                attention[
                    mask
                ] = F.softmax(

                    scores[
                        mask
                    ],

                    dim=0
                )


        # ====================================================
        # WEIGHTED VALUES
        # ====================================================

        weighted_values = (

            attention.unsqueeze(
                -1
            )

            * v_source
        )


        # ====================================================
        # AGGREGATE INTO TARGET NODES
        # ====================================================

        output = torch.zeros(

            num_nodes,

            self.num_heads,

            self.head_dim,

            device=x.device,

            dtype=x.dtype
        )


        output.index_add_(

            0,

            target,

            weighted_values
        )


        # ====================================================
        # MERGE HEADS
        #
        # [N, 4, 16]
        #
        # ->
        #
        # [N, 64]
        # ====================================================

        output = output.reshape(

            num_nodes,

            self.hidden_dim
        )


        output = (
            self.out_projection(
                output
            )
        )


        if return_attention:

            return (
                output,
                attention
            )


        return output


# ============================================================
# 7. GRAPH TRANSFORMER LAYER
# ============================================================

class GoalConditionedGraphTransformerLayer(
    nn.Module
):

    def __init__(
        self,
        hidden_dim,
        num_heads,
        relation_dim,
        goal_embed_dim,
        ff_dim,
        dropout
    ):

        super().__init__()


        # ====================================================
        # MULTI-HEAD GRAPH ATTENTION
        # ====================================================

        self.attention = (
            GoalConditionedGraphMultiHeadAttention(

                hidden_dim=hidden_dim,

                num_heads=num_heads,

                relation_dim=relation_dim,

                goal_embed_dim=goal_embed_dim
            )
        )


        # ====================================================
        # LAYER NORMALIZATION
        # ====================================================

        self.norm1 = nn.LayerNorm(
            hidden_dim
        )

        self.norm2 = nn.LayerNorm(
            hidden_dim
        )


        # ====================================================
        # FEED FORWARD NETWORK
        #
        # 64 -> 128 -> 64
        # ====================================================

        self.feed_forward = nn.Sequential(

            nn.Linear(
                hidden_dim,
                ff_dim
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                ff_dim,
                hidden_dim
            )
        )


        self.dropout = nn.Dropout(
            dropout
        )


    def forward(

        self,

        x,

        edge_index,

        edge_attr,

        goal_embeddings,

        return_attention=False

    ):


        # ====================================================
        # ATTENTION
        # ====================================================

        if return_attention:

            attention_output, attention = (

                self.attention(

                    x,

                    edge_index,

                    edge_attr,

                    goal_embeddings,

                    return_attention=True
                )
            )

        else:

            attention_output = (

                self.attention(

                    x,

                    edge_index,

                    edge_attr,

                    goal_embeddings,

                    return_attention=False
                )
            )


        # ====================================================
        # RESIDUAL + NORM
        # ====================================================

        x = self.norm1(

            x

            + self.dropout(
                attention_output
            )
        )


        # ====================================================
        # FEED FORWARD
        # ====================================================

        ff_output = (
            self.feed_forward(
                x
            )
        )


        # ====================================================
        # RESIDUAL + NORM
        # ====================================================

        x = self.norm2(

            x

            + self.dropout(
                ff_output
            )
        )


        if return_attention:

            return (
                x,
                attention
            )


        return x


# ============================================================
# 8. COMPLETE GOAL-CONDITIONED GRAPH TRANSFORMER
# ============================================================

class GoalConditionedGraphTransformer(
    nn.Module
):

    def __init__(

        self,

        input_dim=24,

        hidden_dim=64,

        num_heads=4,

        num_layers=3,

        relation_dim=13,

        ff_dim=128,

        dropout=0.1,

        num_goals=9,

        goal_embed_dim=16

    ):

        super().__init__()


        # ====================================================
        # NODE ENCODER
        #
        # 24 -> 64 -> 64
        # ====================================================

        self.node_encoder = nn.Sequential(

            nn.Linear(
                input_dim,
                hidden_dim
            ),

            nn.GELU(),

            nn.Linear(
                hidden_dim,
                hidden_dim
            )
        )


        # ====================================================
        # GOAL EMBEDDING
        #
        # 9 goals -> 16 dimensions
        # ====================================================

        self.goal_embedding = nn.Embedding(

            num_goals,

            goal_embed_dim
        )


        # ====================================================
        # 3 GRAPH TRANSFORMER LAYERS
        # ====================================================

        self.layers = nn.ModuleList(

            [

                GoalConditionedGraphTransformerLayer(

                    hidden_dim=hidden_dim,

                    num_heads=num_heads,

                    relation_dim=relation_dim,

                    goal_embed_dim=goal_embed_dim,

                    ff_dim=ff_dim,

                    dropout=dropout
                )

                for _ in range(
                    num_layers
                )
            ]
        )


        # ====================================================
        # ACTION HEAD
        #
        # 64 -> 64 -> 7
        # ====================================================

        self.action_head = nn.Sequential(

            nn.Linear(
                hidden_dim,
                hidden_dim
            ),

            nn.GELU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                hidden_dim,
                OUTPUT_DIM
            )
        )


    def forward(

        self,

        x,

        edge_index,

        edge_attr,

        goal,

        # ----------------------------------------------------
        # Your video-generator passes batch=batch.
        #
        # Original training model did NOT need batch because
        # every graph has exactly 9 nodes.
        #
        # We accept it here simply so your generator works.
        # It does NOT change the model calculation.
        # ----------------------------------------------------
        batch=None,

        return_attention=False

    ):


        # ====================================================
        # NODE ENCODING
        # ====================================================

        x = self.node_encoder(
            x
        )


        # ====================================================
        # GOAL EMBEDDING
        # ====================================================

        graph_goal_embeddings = (

            self.goal_embedding(
                goal
            )
        )


        # ====================================================
        # EVERY GRAPH = EXACTLY 9 NODES
        # ====================================================

        nodes_per_graph = 9


        goal_embeddings = (

            graph_goal_embeddings

            .repeat_interleave(

                nodes_per_graph,

                dim=0
            )
        )


        # ====================================================
        # SAFETY CHECK
        # ====================================================

        if (
            goal_embeddings.size(0)
            !=
            x.size(0)
        ):

            raise RuntimeError(

                "Goal embedding/node count mismatch: "

                f"goal_embeddings="
                f"{goal_embeddings.size(0)}, "

                f"nodes="
                f"{x.size(0)}"
            )


        # ====================================================
        # TRANSFORMER LAYERS
        # ====================================================

        all_attention = []


        for layer in self.layers:


            if return_attention:

                x, attention = layer(

                    x,

                    edge_index,

                    edge_attr,

                    goal_embeddings,

                    return_attention=True
                )


                all_attention.append(
                    attention
                )


            else:

                x = layer(

                    x,

                    edge_index,

                    edge_attr,

                    goal_embeddings,

                    return_attention=False
                )


        # ====================================================
        # GRAPH MEAN POOLING
        # ====================================================

        num_graphs = (
            goal.size(0)
        )


        x = x.view(

            num_graphs,

            nodes_per_graph,

            -1
        )


        graph_representation = (

            x.mean(
                dim=1
            )
        )


        # ====================================================
        # ACTION PREDICTION
        # ====================================================

        action = (

            self.action_head(
                graph_representation
            )
        )


        if return_attention:

            return (

                action,

                all_attention
            )


        return action


# ============================================================
# 9. CREATE MODEL
# ============================================================

print("\n" + "=" * 80)

print(
    "CREATING MODEL"
)

print("=" * 80)


model = GoalConditionedGraphTransformer(

    input_dim=INPUT_DIM,

    hidden_dim=HIDDEN_DIM,

    num_heads=NUM_HEADS,

    num_layers=NUM_LAYERS,

    relation_dim=RELATION_DIM,

    ff_dim=FF_DIM,

    dropout=DROPOUT,

    num_goals=NUM_GOALS,

    goal_embed_dim=GOAL_EMBED_DIM
)


# ============================================================
# 10. VERIFY CHECKPOINT ARCHITECTURE
# ============================================================

model_keys = set(
    model.state_dict().keys()
)

checkpoint_keys = set(
    checkpoint[
        "model_state_dict"
    ].keys()
)


missing_keys = sorted(
    model_keys
    -
    checkpoint_keys
)


unexpected_keys = sorted(
    checkpoint_keys
    -
    model_keys
)


print(
    "\nMissing keys:",
    len(missing_keys)
)

if missing_keys:

    for key in missing_keys:

        print(
            "  ",
            key
        )


print(
    "\nUnexpected keys:",
    len(unexpected_keys)
)

if unexpected_keys:

    for key in unexpected_keys:

        print(
            "  ",
            key
        )


if (
    len(missing_keys) != 0
    or
    len(unexpected_keys) != 0
):

    raise RuntimeError(
        "\nCHECKPOINT ARCHITECTURE DOES NOT MATCH."
    )


print(
    "\n✓ CHECKPOINT ARCHITECTURE MATCHES EXACTLY"
)


# ============================================================
# 11. LOAD TRAINED WEIGHTS
# ============================================================

model.load_state_dict(

    checkpoint[
        "model_state_dict"
    ]
)


model = model.to(
    DEVICE
)

model.eval()


# ============================================================
# 12. NORMALIZATION TENSORS
# ============================================================

feature_mean = torch.as_tensor(

    feature_mean,

    dtype=torch.float32,

    device=DEVICE
)


feature_std = torch.as_tensor(

    feature_std,

    dtype=torch.float32,

    device=DEVICE
)


feature_std = torch.clamp(

    feature_std,

    min=1e-8
)


# ============================================================
# 13. FINAL CHECK
# ============================================================

print("\n" + "=" * 80)

print(
    "✓ MODEL LOADED SUCCESSFULLY"
)

print("=" * 80)


print(
    "\nModel device:",
    next(model.parameters()).device
)


print(
    "feature_mean shape:",
    tuple(feature_mean.shape)
)


print(
    "feature_std shape:",
    tuple(feature_std.shape)
)


print(
    "Training mode:",
    model.training
)


print(
    "\nBest validation MSE:",
    checkpoint.get(
        "best_val_mse",
        "not stored"
    )
)


print("\nREADY.")

print(
    "Now run your ATTENTION 3D video-generator cell."
)