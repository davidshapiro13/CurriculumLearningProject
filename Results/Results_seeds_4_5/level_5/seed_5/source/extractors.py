"""Feature extractor used when ENV_MULTI_INPUT is True."""
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class BodyTrackExtractor(BaseFeaturesExtractor):
    """Passes the body state through and gives the track its own small encoder."""

    def __init__(self, observation_space, track_features=64):
        body = observation_space['body'].shape[0]
        track = observation_space['track'].shape[0]
        super().__init__(observation_space, features_dim=body + track_features)
        self.track_net = nn.Sequential(nn.Linear(track, 64), nn.ReLU(),
                                       nn.Linear(64, track_features), nn.ReLU())

    def forward(self, observations):
        return torch.cat((observations['body'], self.track_net(observations['track'])), dim=1)
