"""Bellman targets shared by the controlled and D3QN training loops."""
import torch


@torch.no_grad()
def bellman_targets(online, target, next_states, rewards, terminals, gamma, *, double):
    """Double DQN selects with online Q and evaluates with target Q.

    Disable dropout during action selection and restore the online model mode.
    Terminal transitions receive only their immediate reward.
    """
    target_values = target(next_states)
    if double:
        was_training = online.training
        try:
            online.eval()
            actions = online(next_states).argmax(dim=1, keepdim=True)
        finally:
            online.train(was_training)
        next_values = target_values.gather(1, actions)
    else:
        next_values = target_values.max(dim=1, keepdim=True).values
    return rewards + gamma * next_values * (1.0 - terminals)
