#!/usr/bin/env python3
"""
Filter BC datasets for CarRacing:

- keeps only episodes whose TOTAL RETURN is above a threshold
  (separate thresholds for human and agent)
- writes per-file filtered outputs to:
    data/preprocessed/human/
    data/preprocessed/agent/

Usage (from repo root):
  python3 Training/track4_cars_pretraining/preprocess_bc_dataset.py

You can change thresholds:
  python3 Training/track4_cars_pretraining/preprocess_bc_dataset.py \
      --human-min-return 860 --agent-min-return 650
"""

import argparse
from pathlib import Path
from typing import List

import numpy as np


def get_episode_ids(dones: np.ndarray, episodes_in_file) -> np.ndarray:
    """
    Return per-step episode ids.

    Prefer the stored 'episodes' array if present;
    otherwise reconstruct via cumulative sum of dones.
    """
    if episodes_in_file is not None:
        return episodes_in_file
    dones_int = np.asarray(dones, dtype=int)
    return np.cumsum(dones_int)


def filter_file_by_return(
    path: Path,
    out_dir: Path,
    min_return: float,
) -> None:
    """
    Load one .npz file, keep only episodes with total return >= min_return,
    and save them to out_dir with the same filename.

    Reindexes episodes in the output to 0..(num_kept_episodes-1).
    """
    data = np.load(path, mmap_mode="r")
    obs = data["obs"]
    actions = data["actions"]
    rewards = data["rewards"]
    dones = data["dones"]
    episodes_in = data["episodes"] if "episodes" in data.files else None

    episodes = get_episode_ids(dones, episodes_in)
    unique_ids = np.unique(episodes)

    kept_ids = []
    for eid in unique_ids:
        mask = (episodes == eid)
        ep_return = float(rewards[mask].sum())
        if ep_return >= min_return:
            kept_ids.append(eid)

    if len(kept_ids) == 0:
        print(f"[SKIP] {path.name}: no episodes with return >= {min_return}")
        return

    kept_ids_sorted = np.sort(np.asarray(kept_ids))
    step_mask = np.isin(episodes, kept_ids_sorted)

    # Reindex episodes to 0..K-1 in the output
    id_map = {old_id: new_idx for new_idx, old_id in enumerate(kept_ids_sorted)}
    new_episodes = np.vectorize(id_map.get)(episodes[step_mask]).astype(np.int32)

    obs_out = obs[step_mask]
    actions_out = actions[step_mask]
    rewards_out = rewards[step_mask]
    dones_out = dones[step_mask]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / path.name

    np.savez_compressed(
        out_path,
        obs=obs_out,
        actions=actions_out,
        rewards=rewards_out,
        dones=dones_out,
        episodes=new_episodes,
    )

    print(
        f"[OK] {path.name}: kept {len(kept_ids)} / {len(unique_ids)} episodes, "
        f"{step_mask.sum()} / {len(episodes)} steps (min_return={min_return}) "
        f"-> {out_path}"
    )


def process_group(
    paths: List[Path],
    out_dir: Path,
    min_return: float,
    label: str,
) -> None:
    if not paths:
        print(f"\nNo {label} files found, skipping.")
        return

    print(f"\nProcessing {label} files (min_return={min_return}):")
    for p in paths:
        filter_file_by_return(p, out_dir, min_return)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Root data directory (default: <script_dir>/data)",
    )
    parser.add_argument(
        "--human-min-return",
        type=float,
        default=850.0,
        help="Minimum TOTAL return to keep for human episodes",
    )
    parser.add_argument(
        "--agent-min-return",
        type=float,
        default=600.0,
        help="Minimum TOTAL return to keep for agent episodes",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    data_root = Path(args.data_root) if args.data_root else script_dir / "data"

    print(f"Data root: {data_root}")
    print(f"Human min return: {args.human_min_return}")
    print(f"Agent min return: {args.agent_min_return}")

    human_in = sorted(data_root.glob("human_raw/car_human_data*.npz"))
    agent_in = sorted((data_root / "track3_cars-agent_treti_pokus/nic/").glob("*.npz"))

    human_out = data_root / "preprocessed" / "human"
    agent_out = data_root / "preprocessed" / "agent"

    print("\nHuman input files:")
    for p in human_in:
        print(" ", p)
    print("Agent input files:")
    for p in agent_in:
        print(" ", p)

    process_group(human_in, human_out, args.human_min_return, "HUMAN")
    process_group(agent_in, agent_out, args.agent_min_return, "AGENT")


if __name__ == "__main__":
    main()
