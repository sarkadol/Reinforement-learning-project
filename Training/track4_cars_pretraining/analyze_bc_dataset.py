#!/usr/bin/env python3
"""
Lightweight analysis of human vs agent BC datasets for CarRacing.

It only loads rewards + dones/episodes (not obs), so it won't run out of RAM.

Usage:
  python3 Training/track4_cars_pretraining/analyze_bc_dataset.py --show
"""

import argparse
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt


# Use explicit colors so hist & boxplot match
COLOR_HUMAN = "#1f77b4"   # default matplotlib blue
COLOR_AGENT = "#ff7f0e"   # default matplotlib orange


def infer_episodes_from_dones(dones: np.ndarray) -> np.ndarray:
    """Turn a dones array into episode IDs 0,1,2,..."""
    episodes = np.zeros_like(dones, dtype=np.int32)
    ep_id = 0
    for i, d in enumerate(dones):
        episodes[i] = ep_id   # assign current episode
        if d:                 # then advance for the *next* step
            ep_id += 1
    return episodes


def compute_episode_stats(
    rewards: np.ndarray,
    episodes: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute per-episode:
      - ids
      - returns (sum of rewards)
      - lengths
      - last_rewards (reward on the final step of the episode)
    """
    episode_ids = np.unique(episodes)
    returns = []
    lengths = []
    last_rewards = []

    for eid in episode_ids:
        mask = (episodes == eid)
        ep_rewards = rewards[mask]
        returns.append(ep_rewards.sum())
        lengths.append(len(ep_rewards))
        last_rewards.append(ep_rewards[-1])

    return (
        episode_ids,
        np.asarray(returns, np.float32),
        np.asarray(lengths, np.int32),
        np.asarray(last_rewards, np.float32),
    )


def collect_stats_from_files(paths: List[Path]):
    """
    Returns:
        returns_all, lengths_all, labels_all, last_rewards_all
    """
    if not paths:
        return None, None, None, None

    all_returns = []
    all_lengths = []
    all_labels = []
    all_last_rewards = []

    total_steps = 0
    total_episodes = 0

    for p in paths:
        data = np.load(p, mmap_mode="r")
        rewards = data["rewards"]

        if "episodes" in data.files:
            episodes = data["episodes"]
        else:
            # Human data: infer episodes from dones (correct off-by-one)
            dones = np.asarray(data["dones"], dtype=bool)
            episodes = infer_episodes_from_dones(dones)

        episode_ids, returns, lengths, last_rewards = compute_episode_stats(
            rewards, episodes
        )

        labels_this = np.array(
            [f"{p.name}:ep{int(eid)}" for eid in episode_ids],
            dtype=object,
        )

        all_returns.append(returns)
        all_lengths.append(lengths)
        all_labels.append(labels_this)
        all_last_rewards.append(last_rewards)

        total_steps += len(rewards)
        total_episodes += len(episode_ids)

        print(f"Loaded {p}: steps={len(rewards)}, episodes={len(episode_ids)}")

    returns_all = np.concatenate(all_returns, axis=0)
    lengths_all = np.concatenate(all_lengths, axis=0)
    labels_all = np.concatenate(all_labels, axis=0)
    last_rewards_all = np.concatenate(all_last_rewards, axis=0)

    print(f"  -> aggregated: steps={total_steps}, episodes={total_episodes}")
    return returns_all, lengths_all, labels_all, last_rewards_all


def print_stats(label: str, returns: np.ndarray, lengths: np.ndarray):
    print(f"\n=== {label} dataset ===")
    print(f" episodes:        {len(returns)}")
    print(f" return mean:     {returns.mean():.2f}")
    print(f" return std:      {returns.std():.2f}")
    print(f" return min/max:  {returns.min():.2f} / {returns.max():.2f}")
    print(f" return median:   {np.median(returns):.2f}")
    print(f" return 25/75%%:  {np.percentile(returns, 25):.2f} / "
          f"{np.percentile(returns, 75):.2f}")
    print(f" length mean:     {lengths.mean():.1f}")
    print(f" length min/max:  {lengths.min():.0f} / {lengths.max():.0f}")


def print_worst_episodes(
    label: str,
    metric: Optional[np.ndarray],
    ep_labels: Optional[np.ndarray],
    metric_name: str,
    k: int = 5,
):
    """Print k worst episodes wrt. given metric (smallest = worst)."""
    if metric is None or ep_labels is None or len(metric) == 0:
        return

    k = min(k, len(metric))
    idx_sorted = np.argsort(metric)[:k]

    print(f"\n{label}: {k} worst episodes by {metric_name} (from worst):")
    for rank, idx in enumerate(idx_sorted, start=1):
        print(f"  {rank}. {ep_labels[idx]}  {metric_name}={metric[idx]:.2f}")


def make_plots(
    human_ret: Optional[np.ndarray],
    human_len: Optional[np.ndarray],
    agent_ret: Optional[np.ndarray],
    agent_len: Optional[np.ndarray],
):
    """
    Create:
      - fig_rewards: separate human/agent reward plots (hist + box each)
      - fig_summary: total steps + finished/truncated matrix
    """
    # --------- Figure 1: separate reward plots ---------
    fig_rewards, axes = plt.subplots(2, 2, figsize=(10, 8))
    ax_h_hist, ax_h_box = axes[0]
    ax_a_hist, ax_a_box = axes[1]

    # Human rewards
    if human_ret is not None and len(human_ret) > 0:
        ax_h_hist.hist(
            human_ret,
            bins=30,
            alpha=0.8,
            edgecolor="black",
            color=COLOR_HUMAN,
        )
        ax_h_hist.set_title("Human: episode returns (histogram)")
        ax_h_hist.set_xlabel("Return")
        ax_h_hist.set_ylabel("Count")

        bp_h = ax_h_box.boxplot(
            [human_ret],
            labels=["human"],
            showfliers=True,
            patch_artist=True,
        )
        bp_h["boxes"][0].set_facecolor(COLOR_HUMAN)
        bp_h["boxes"][0].set_edgecolor("black")
        ax_h_box.set_title("Human: return distribution (boxplot)")
        ax_h_box.set_ylabel("Return")
    else:
        ax_h_hist.set_visible(False)
        ax_h_box.set_visible(False)

    # Agent rewards
    if agent_ret is not None and len(agent_ret) > 0:
        ax_a_hist.hist(
            agent_ret,
            bins=30,
            alpha=0.8,
            edgecolor="black",
            color=COLOR_AGENT,
        )
        ax_a_hist.set_title("Agent: episode returns (histogram)")
        ax_a_hist.set_xlabel("Return")
        ax_a_hist.set_ylabel("Count")

        bp_a = ax_a_box.boxplot(
            [agent_ret],
            labels=["agent"],
            showfliers=True,
            patch_artist=True,
        )
        bp_a["boxes"][0].set_facecolor(COLOR_AGENT)
        bp_a["boxes"][0].set_edgecolor("black")
        ax_a_box.set_title("Agent: return distribution (boxplot)")
        ax_a_box.set_ylabel("Return")
    else:
        ax_a_hist.set_visible(False)
        ax_a_box.set_visible(False)

    fig_rewards.tight_layout()

    # --------- Figure 2: total steps + finished/truncated matrix ---------
    fig_summary, axes2 = plt.subplots(1, 2, figsize=(10, 4))
    ax_steps, ax_mat = axes2

    # (a) Bar chart – total number of observations (steps)
    labels = []
    values = []

    if human_len is not None and len(human_len) > 0:
        labels.append("human")
        values.append(int(human_len.sum()))

    if agent_len is not None and len(agent_len) > 0:
        labels.append("agent")
        values.append(int(agent_len.sum()))

    if values:
        x = np.arange(len(values))
        ax_steps.bar(x, values)
        ax_steps.set_xticks(x)
        ax_steps.set_xticklabels(labels)
        ax_steps.set_title("Total number of observations (steps)")
        ax_steps.set_ylabel("Steps")
    else:
        ax_steps.set_visible(False)

    # (b) Matrix human/agent vs finished/truncated
    def finished_truncated_counts(lengths: Optional[np.ndarray]):
        if lengths is None or len(lengths) == 0:
            return 0, 0
        finished = int(np.sum(lengths < 1000))
        truncated = int(np.sum(lengths == 1000))
        return finished, truncated

    h_finished, h_trunc = finished_truncated_counts(human_len)
    a_finished, a_trunc = finished_truncated_counts(agent_len)

    # Rows: human, agent; Cols: finished, truncated
    mat = np.array([[h_finished, h_trunc],
                    [a_finished, a_trunc]], dtype=int)

    im = ax_mat.imshow(mat, interpolation="nearest")
    ax_mat.set_title("Episodes: finished vs truncated")
    ax_mat.set_xticks([0, 1])
    ax_mat.set_xticklabels(["finished (<1000)", "truncated (1000)"], rotation=30)
    ax_mat.set_yticks([0, 1])
    ax_mat.set_yticklabels(["human", "agent"])

    # Annotate counts in each cell
    for i in range(2):
        for j in range(2):
            ax_mat.text(
                j,
                i,
                str(mat[i, j]),
                ha="center",
                va="center",
                color="white" if mat[i, j] > 0 else "black",
            )

    fig_summary.colorbar(im, ax=ax_mat, fraction=0.046, pad=0.04)
    fig_summary.tight_layout()

    return fig_rewards, fig_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Root data directory (default: <script_dir>/data)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show matplotlib figure instead of saving",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    data_root = Path(args.data_root) if args.data_root else script_dir / "data" / "preprocessed"
    print(f"Data root: {data_root}")

    human_paths = sorted(data_root.glob("human/*"))
    agent_paths = sorted((data_root / "agent").glob("*.npz"))

    print("\nHuman files:")
    for p in human_paths:
        print(" ", p)
    print("Agent files:")
    for p in agent_paths:
        print(" ", p)

    human_ret = human_len = human_labels = human_last = None
    if human_paths:
        human_ret, human_len, human_labels, human_last = collect_stats_from_files(human_paths)
        print_stats("HUMAN", human_ret, human_len)
        print_worst_episodes("HUMAN", human_ret, human_labels, "return", k=5)
        print_worst_episodes("HUMAN", human_last, human_labels, "last_reward", k=5)

    agent_ret = agent_len = agent_labels = agent_last = None
    if agent_paths:
        agent_ret, agent_len, agent_labels, agent_last = collect_stats_from_files(agent_paths)
        print_stats("AGENT", agent_ret, agent_len)
        print_worst_episodes("AGENT", agent_ret, agent_labels, "return", k=5)
        print_worst_episodes("AGENT", agent_last, agent_labels, "last_reward", k=5)

    fig_rewards, fig_summary = make_plots(human_ret, human_len, agent_ret, agent_len)

    if args.show:
        plt.show()
    else:
        plots_dir = script_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        out_rewards = plots_dir / "bc_rewards_human_vs_agent.png"
        out_summary = plots_dir / "bc_summary_human_vs_agent.png"

        fig_rewards.savefig(out_rewards, dpi=200)
        fig_summary.savefig(out_summary, dpi=200)

        print(f"\nSaved plots to:\n  {out_rewards}\n  {out_summary}")


if __name__ == "__main__":
    main()
