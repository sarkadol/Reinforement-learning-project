import gymnasium as gym
from gymnasium.wrappers import ArrayConversion, RecordEpisodeStatistics 
import numpy as np
from time import sleep
import torch
import torch.nn as nn
from typing import Tuple
from torch.distributions import Categorical


"""
    Please make sure this script does not import anything outside of
    - the standard library,
    - PyTorch, and
    - the packages listed in requirements.txt.
"""


# Specify your team name in a global variable like so:
TEAM_NAME = "Sarka_Diana"



class PolicyNet(nn.Module):
    """
    Policy network: takes state as input, outputs action logits.
    Use with torch.distributions.Categorical(logits=...).
    """
    def __init__(self, obs_dim: int, n_actions: int):
        super().__init__()
        self.input_layer = nn.Linear(obs_dim, 128)
        self.hidden_layer1 = nn.ReLU()
        self.hidden_layer2 = nn.Linear(128, 128)
        self.hidden_layer3 = nn.ReLU()
        self.output_layer = nn.Linear(128, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: returns logits over actions.
        """
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).to(next(self.parameters()).device).float()
        elif x.dim() == 1:
            x = x.unsqueeze(0)

        x = self.input_layer(x)
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = self.output_layer(x)  # logits
        return x

    @torch.no_grad()
    def act(self, observed_state: torch.Tensor) -> torch.Tensor:
        """
        Stochastic PG action: sample a_t ~ π(a|s)
        """
        logits = self.forward(observed_state)
        dist = Categorical(logits=logits)
        action = dist.sample()  # tensor scalar
        return action

    def save(self, path: str) -> None:
        torch.save(self.state_dict(), path)


class Policy:
    """
        Basic policy wrapper that enables loading and evaluating a pre-trained
        neural network policy.

        Modify the logic in the load and act functions to reflect your
        specific model architecture and other needs.

        Your agent will be evaluated by:
            a) Loading the approapriate model weights by calling the method load("agent/weights.pth")
            b) Interacting with the agent via act(observation) 
    """

    def __init__(self):
        self.model = None

    def load(self, model_path : str) -> None:
        """
            Construct and load pre-trained model from specified path
        """
        lunar_action_count = 4
        lunar_obs_dim = 8
        self.model = PolicyNet(obs_dim=lunar_obs_dim,
                                n_actions=lunar_action_count)
        self.model.load_state_dict(torch.load(model_path))

        # Set mode to eval (no gradient accumulation, etc.)
        self.model.eval()


    def act(self, observation : torch.Tensor) -> int:
        """
            Get action for a single observation from policy. 
        """
        if self.model is None:
            raise ValueError("Model was not loaded successfully. Call load(path) before act().")

        # Get action from model
        action = self.model.act(observation)

        # Convert the single action to an integer for gym
        action = action.item()
        return action


class EnvironmentWrapper:
    """
        Basic environment wrapper that enables us to evaluate with the same
        environment transformations as you did during training.

        If you've used any wrappers that transform observations, actions,
        rewards and you want them to be applied during evaluation, you need to
        supply them here. See the example in the constructor.

        Your agent will interact with the evaluation environment via:
            a) Constructing the EnvWrapper with the env instance
            b) Applying wrappers you used in __init__
            c) Interacting with the env via reset() and step()

        You need to implement steps b) and c) as needed.

    """

    def __init__(self, env : gym.Env) -> None:
        """
            env - instance of a gym environment that will be wrapped
            

            Since we applied the ArrayConversion wrapper during training,
            we also need to apply it here to take effect during evaluation.
        """
        self.wrapped_env = ArrayConversion(env=env, env_xp=np, target_xp=torch)

    def reset(self, *args, **kwargs) -> Tuple[np.ndarray, dict]:
        return self.wrapped_env.reset(*args, **kwargs)

    def step(self, action : int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        # You can also adjust the interaction here if needed.
        return self.wrapped_env.step(action)
