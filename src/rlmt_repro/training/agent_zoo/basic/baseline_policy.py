import torch
import torch.nn.functional as F

import pufferlib
import pufferlib.models
import pufferlib.emulation
from markdown_it.rules_inline import entity
from pufferlib.emulation import unpack_batched_obs

from nmmo.entity.entity import EntityState

EntityId = EntityState.State.attr_name_to_col["id"]

# NOTE: a workaround for the torch.complier problem. TODO: try torch 2.2
# unpack_batched_obs = torch.compiler.disable(unpack_batched_obs)


class Recurrent(pufferlib.models.RecurrentWrapper):
    def __init__(self, env, policy, input_size=256, hidden_size=256, num_layers=1):
        super().__init__(env, policy, input_size, hidden_size, num_layers)


class Baseline(pufferlib.models.Policy):
    """Improved baseline policy by JimyhZhu"""

    def __init__(self, env, input_size=256, hidden_size=256, task_size=2048, crop=7, no_item=False, no_npcs=False):
        super().__init__(env)

        self.unflatten_context = env.unflatten_context

        self.tile_encoder = TileEncoder(input_size, crop=crop)
        entity_dim = 17
        if no_item:
            entity_dim-=1
        if no_npcs:
            entity_dim-=1
        self.player_encoder = PlayerEncoder(input_size, hidden_size, entity_dim=entity_dim, no_npcs=no_npcs)
        # self.item_encoder = ItemEncoder(input_size, hidden_size)
        # self.inventory_encoder = InventoryEncoder(input_size, hidden_size)
        # self.market_encoder = MarketEncoder(input_size, hidden_size)
        # self.task_encoder = TaskEncoder(input_size, hidden_size, task_size)
        self.proj_fc = torch.nn.Linear(2 * input_size + hidden_size, input_size)
        self.action_decoder = ActionDecoder(input_size, hidden_size)
        self.value_head = torch.nn.Linear(hidden_size, 1)

    def encode_observations(self, flat_observations):
        env_outputs = unpack_batched_obs(flat_observations, self.unflatten_context)
        tile = self.tile_encoder(env_outputs["Tile"])
        player_embeddings, my_agent = self.player_encoder(
            env_outputs["Entity"], env_outputs["AgentId"][:, 0]
        )

        # item_embeddings = self.item_encoder(env_outputs["Inventory"])
        # market_embeddings = self.item_encoder(env_outputs["Market"])  # no_pooling
        # market = self.market_encoder(market_embeddings)  # fc +mean pooling already applied
        # task = self.task_encoder(env_outputs["Task"])
        # pooled_item_embeddings = item_embeddings.mean(dim=1)
        pooled_player_embeddings = player_embeddings.mean(dim=1)
        obs = torch.cat(
            [tile, my_agent, pooled_player_embeddings], dim=-1
        )
        obs = self.proj_fc(obs)

        # Pad the embeddings to make them the same size to the action_decoder
        # This is a workaround for the fact that the action_decoder expects the same number of actions including no-op
        embedding = player_embeddings
        padded_embeddings = []
        padding_size = 1  # The size of padding to be added
        padding = torch.zeros(
            embedding.size(0), padding_size, embedding.size(2), device=embedding.device
        )
        padded_embedding = torch.cat([embedding, padding], dim=1)
        # Replace the original embeddings with the padded versions
        player_embeddings = padded_embedding

        return obs, (
            player_embeddings,
            env_outputs["ActionTargets"],
        )
    # return was changed, so it might induce some changes in lstm part?

    def decode_actions(self, hidden, lookup):
        actions = self.action_decoder(hidden, lookup)
        value = self.value_head(hidden)
        return actions, value


class TileEncoder(torch.nn.Module):
    def __init__(self, input_size, crop = 7):
        super().__init__()
        # self.tile_offset = torch.tensor([i * 256 for i in range(3)])
        self.embedding = torch.nn.Embedding(256, 32)
        self.crop = crop
        if crop < 5:
            pad = 1
            k = 0
        else:
            pad = 0
            k = 4
        self.tile_conv_1 = torch.nn.Conv2d(32, 32, 3, padding=pad)
        self.tile_conv_2 = torch.nn.Conv2d(32, 8, 3, padding=pad)
        self.tile_fc = torch.nn.Linear(8 * (self.crop-k) * (self.crop-k), input_size)


    def forward(self, tile):
        tile = self.embedding(tile.long().clip(0, 255))

        agents, tiles, features, embed = tile.shape
        tile = (
            tile.view(agents, tiles, features * embed)
            .transpose(1, 2)
            .view(agents, features * embed, self.crop, self.crop)
        )

        tile = F.relu(self.tile_conv_1(tile))
        tile = F.relu(self.tile_conv_2(tile))
        tile = tile.contiguous().view(agents, -1)
        tile = F.relu(self.tile_fc(tile))

        return tile


class PlayerEncoder(torch.nn.Module):
    def __init__(self, input_size, hidden_size, entity_dim=17, no_npcs=False):
        super().__init__()

        self.entity_dim = entity_dim
        self.num_classes_npc_type = 5  # only using npc_type for one hot (0,4)
        inp_dim = self.entity_dim if no_npcs  else self.entity_dim + 5 -1
        self.agent_fc = torch.nn.Linear(inp_dim, hidden_size)
        self.my_agent_fc = torch.nn.Linear(inp_dim, input_size)

        self.no_npcs = no_npcs
        # print("test")

    def forward(self, agents, my_id):
        if getattr(self, 'no_npcs', False):
            one_hot_agents = agents.float()
        else:
            npc_type = agents[:, :, 1]
            one_hot_npc_type = F.one_hot(
                npc_type.long(), num_classes=self.num_classes_npc_type
            ).float()  # Subtract 1 if npc_type starts from 1
            one_hot_agents = torch.cat(
                [agents[:, :, :1], one_hot_npc_type, agents[:, :, 2:]], dim=-1
            ).float()


        agent_ids = one_hot_agents[:, :, EntityId]
        mask = (agent_ids == my_id.unsqueeze(1)) & (agent_ids != 0)
        mask = mask.int()
        row_indices = torch.where(
            mask.any(dim=1), mask.argmax(dim=1), torch.zeros_like(mask.sum(dim=1))
        )

        # batch, agent, attrs, embed = agent_embeddings.shape
        my_agent_embeddings = one_hot_agents[torch.arange(one_hot_agents.shape[0]), row_indices]

        device = self.agent_fc.weight.device
        one_hot_agents = one_hot_agents.to(device)
        my_agent_embeddings = my_agent_embeddings.to(device)

        agent_embeddings = self.agent_fc(one_hot_agents)
        my_agent_embeddings = self.my_agent_fc(my_agent_embeddings)
        my_agent_embeddings = F.relu(my_agent_embeddings)

        return agent_embeddings, my_agent_embeddings

class ActionDecoder(torch.nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.layers = torch.nn.ModuleDict(
            {
                "attack_style": torch.nn.Linear(hidden_size, 3),
                "attack_target": torch.nn.Linear(hidden_size, hidden_size),
                "move": torch.nn.Linear(hidden_size, 5),
            }
        )

    def apply_layer(self, layer, embeddings, mask, hidden):
        hidden = layer(hidden)
        if hidden.dim() == 2 and embeddings is not None:
            hidden = torch.matmul(embeddings, hidden.unsqueeze(-1)).squeeze(-1)

        if mask is not None:
            hidden = hidden.masked_fill(mask == 0, -1e9)

        return hidden

    def forward(self, hidden, lookup):
        (
            player_embeddings,
            action_targets,
        ) = lookup

        embeddings = {
            "attack_target": player_embeddings,
        }

        action_targets = {
            "attack_style": action_targets["Attack"]["Style"],
            "attack_target": action_targets["Attack"]["Target"],
            "move": action_targets["Move"]["Direction"],
        }

        actions = []
        for key, layer in self.layers.items():
            mask = None
            mask = action_targets[key]
            embs = embeddings.get(key)

            action = self.apply_layer(layer, embs, mask, hidden)
            actions.append(action)

        return actions
