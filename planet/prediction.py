"""How well the world model imagines the future, over the planner's 12-step horizon.

Given real episodes, the model filters the real frames up to a step t, then imagines open-loop
with the actions really taken next, exactly as the planner would. The imagined rewards and
decoded images are compared with what really happened.

    mae_by_step         mean |predicted - real| reward, for imagined steps 1 to 12
    image_mse_by_step   mean squared error of the decoded image per pixel, steps 1 to 12
    filtered_mae        reward error from the filtered (posterior) states, a floor to compare with
    filtered_image_mse  image error from the filtered states (the reconstruction), the same floor
    return_mae          mean |predicted - real| return summed over the 12 steps
    return_bias         mean predicted minus real return; positive means the model is optimistic
    sample_spread       std of the predicted 12-step return across samples from the same start:
                        how much randomness the model uses when imagining (0 when deterministic)
"""
import numpy as np
import torch

from .agent import Agent, Episode
from .models import preprocess

EVERY = 5  # A starting point every 5 agent steps.
WARMUP = 5  # Filter a few frames before the first start.
SAMPLES = 10  # Imagined rollouts per starting point; stochastic models differ between samples.
DECODE_CHUNK = 1024  # Images decoded at once, to bound memory next to other runs on the GPU.


def _decode(agent: Agent, features: torch.Tensor) -> torch.Tensor:
    flat = features.reshape(-1, features.size(-1))
    images = [agent.model.decoder(flat[i:i + DECODE_CHUNK]).float() for i in range(0, flat.size(0), DECODE_CHUNK)]
    return torch.cat(images).view(*features.shape[:-1], 3, 64, 64)


def _to_uint8(images: torch.Tensor) -> np.ndarray:
    return ((images + 0.5).clamp(0, 1) * 255).round().byte().cpu().numpy()


@torch.no_grad()  # Not inference_mode: TorchScript's observe trips over inference tensors.
def measure(agent: Agent, episodes: list[Episode], horizon: int | None = None) -> tuple[dict, dict]:
    """Returns the summary numbers and, for a figure, one example of real against imagined frames.

    horizon defaults to the planner's (12 in PlaNet).
    """
    cfg, model, device = agent.cfg, agent.model, agent.device
    length = episodes[0].frames.shape[0]
    horizon = min(horizon or cfg.horizon, length - 1 - WARMUP)  # Only shortens tiny smoke-test episodes.
    step_errors, image_errors, filtered_errors, filtered_images = [], [], [], []
    return_errors, return_biases, spreads = [], [], []
    example = {}
    for index, episode in enumerate(episodes):
        frames = torch.from_numpy(episode.frames).to(device)
        actions = torch.from_numpy(episode.actions).to(device)[None]
        rewards = torch.from_numpy(episode.rewards).to(device)
        images = preprocess(frames, cfg.bit_depth)
        embed = model.encoder(images).float()[None]
        states, beliefs, *_ = model.rssm.observe(embed, actions)
        features = torch.cat([states, beliefs], -1)[0]
        filtered = model.reward(features)[:, 0]
        filtered_errors.append((filtered[1:] - rewards[1:]).abs().mean().item())
        filtered_images.append((_decode(agent, features) - images).square().mean().item())

        starts = torch.arange(WARMUP, length - horizon, EVERY, device=device)
        steps = starts[:, None] + 1 + torch.arange(horizon, device=device)  # Steps imagined from each start.
        plan = actions[0, steps].repeat_interleave(SAMPLES, 0)
        imagined = model.rssm.imagine(states[0, starts].repeat_interleave(SAMPLES, 0),
                                      beliefs[0, starts].repeat_interleave(SAMPLES, 0), plan)
        predicted = model.reward(imagined)[..., 0]
        real = rewards[steps].repeat_interleave(SAMPLES, 0)
        step_errors.append((predicted - real).abs().mean(0).cpu().numpy())
        difference = predicted.sum(1) - real.sum(1)
        return_errors.append(difference.abs().mean().item())
        return_biases.append(difference.mean().item())
        spreads.append(predicted.sum(1).view(len(starts), SAMPLES).std(1).mean().item())

        # Images: the first sample from each start is enough for the error, and far cheaper.
        first = imagined.view(len(starts), SAMPLES, horizon, -1)[:, 0]
        decoded = _decode(agent, first)
        image_errors.append((decoded - images[steps]).square().mean((0, 2, 3, 4)).cpu().numpy())
        if index == 0:
            middle = len(starts) // 2
            example = dict(real=episode.frames[steps[middle].cpu().numpy()], imagined=_to_uint8(decoded[middle]),
                           start=int(starts[middle]))
    summary = dict(
        mae_by_step=[float(x) for x in np.mean(step_errors, 0)],
        image_mse_by_step=[float(x) for x in np.mean(image_errors, 0)],
        filtered_mae=float(np.mean(filtered_errors)),
        filtered_image_mse=float(np.mean(filtered_images)),
        return_mae=float(np.mean(return_errors)),
        return_bias=float(np.mean(return_biases)),
        sample_spread=float(np.mean(spreads)),
        episodes=len(episodes), horizon=horizon, samples=SAMPLES,
    )
    return summary, example
