"""Experiments and figures of the week 12 lecture (FYS4425/9425, spring 2027).

Run:  python make_week12_figures.py
Run in a scratch directory. This trains a new model and writes
week12_*.pdf and tinylm.pt. To reproduce the archived lookup panels,
pass compound.load_model(path) with the archived checkpoint path to
figure_attention and experiment_context. The notebook trains from scratch.
"""
import math

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import torch

from tinylm import (KEYS, PAIRS, LENGTH, VOCAB, sample_batch, entropy_floor, train, lookup_accuracy,
                    loss_by_position)
from compound import run_system
from reliability import task_success, majority

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 110,
                     "savefig.bbox": "tight"})


# ------------------------------------------------------------ 1. training
def figure_training(model, log, floor, save=None):
    """(a) the loss during training; (b) the loss by position, with the
    entropy of the source."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    axes[0].semilogy(log[:, 0], log[:, 1], color=BLUE, lw=1.4, label="all tokens")
    axes[0].semilogy(log[:, 0], log[:, 2], color=RED, lw=1.4, label="values of repeated keys")
    axes[0].axhline(floor.mean(), color=BLUE, lw=0.8, ls=":")
    axes[0].text(log[-1, 0], floor.mean() * 0.72, "entropy of the source", color=BLUE, fontsize=7.5, ha="right")
    axes[0].set_xlabel("optimizer step (128 sequences per batch)")
    axes[0].set_ylabel("cross-entropy (nats)")
    axes[0].set_title("(a) next-token training", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    measured = loss_by_position(model)
    position = np.arange(1, LENGTH)
    values = position % 2 == 1                           # odd positions hold values
    axes[1].plot(position[values], floor[values], color=GREY, lw=3, alpha=0.4)
    axes[1].plot(position[~values], floor[~values], color=GREY, lw=3, alpha=0.4, label="best possible (entropy)")
    axes[1].plot(position[values], measured[values], "o", color=RED, ms=4, label="the model: values")
    axes[1].plot(position[~values], measured[~values], "s", color=BLUE, ms=4, label="the model: keys")
    axes[1].set_ylim(0, max(4.2, measured.max() + 0.6))
    axes[1].set_xlabel("predicted position (zero-based)")
    axes[1].set_ylabel("cross-entropy (nats)")
    axes[1].set_title("(b) fresh sequences: the model against the source", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------------------ 2. attention
def example_sequence(seed=3):
    """One sequence and the labels of its tokens (k7, v21, ...)."""
    tokens, seen = sample_batch(1, np.random.default_rng(seed))
    labels = [f"k{t}" if t < KEYS else f"v{t - KEYS}" for t in tokens[0].tolist()]
    return tokens, seen[0], labels


def figure_attention(model, save=None, seed=3):
    """The attention weights of the two layers for one sequence.  Rows are
    the positions which look, columns the positions looked at; the rows of
    repeated keys are marked."""
    tokens, seen, labels = example_sequence(seed)
    with torch.no_grad():
        model(tokens)
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.4))
    for ax, block, title in zip(axes, model.blocks, ("(a) layer 1", "(b) layer 2")):
        ax.imshow(block.weights[0].numpy(), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(LENGTH)); ax.set_xticklabels(labels, rotation=90, fontsize=6)
        ax.set_yticks(range(LENGTH)); ax.set_yticklabels(labels, fontsize=6)
        for p in np.flatnonzero(seen):
            ax.get_yticklabels()[2 * p].set_color(RED)
            ax.get_yticklabels()[2 * p].set_fontweight("bold")
        ax.set_xlabel("position looked at")
        ax.set_title(title, fontsize=9)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("position which looks (red: a repeated key)")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def attention_summary(model, n=2000, seed=9):
    """At a repeated key, the mean weight of layer 2 on the positions
    of all values that previously followed that key, summed per query."""
    tokens, seen = sample_batch(n, np.random.default_rng(seed))
    with torch.no_grad():
        model(tokens)
    weights = model.blocks[1].weights.numpy()
    total, count = 0.0, 0
    t = tokens.numpy()
    for i in range(n):
        for p in np.flatnonzero(seen[i]):
            earlier = np.flatnonzero(t[i, 0:2 * p:2] == t[i, 2 * p])
            total += weights[i, 2 * p, 2 * earlier + 1].sum()
            count += 1
    return total / count


# ------------------------------------------------------------ 3. context and retrieval
def experiment_context(model, lengths=(12, 14, 16, 20, 24, 28, 32), recalls=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0)):
    """Lookup accuracy and confidence against the length of the sequence,
    and the accuracy of the system against the recall of the retriever,
    with one call and with up to three."""
    by_length = np.array([lookup_accuracy(model, pairs) for pairs in lengths])
    once = np.array([run_system(model, recall=r)[:2] for r in recalls])
    retry = np.array([run_system(model, recall=r, retries=3)[:2] for r in recalls])
    return np.array(lengths), by_length, np.array(recalls), once, retry


def figure_context(lengths, by_length, recalls, once, retry, save=None):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    axes[0].plot(2 * lengths, 100 * by_length[:, 0], color=BLUE, lw=1.4, marker="o", ms=3, label="right answers")
    axes[0].plot(2 * lengths, 100 * by_length[:, 1], color=RED, lw=1.4, marker="o", ms=3, ls="--",
                 label="mean confidence")
    axes[0].axvline(LENGTH, color=GREY, lw=0.8, ls=":")
    axes[0].text(LENGTH + 0.6, 35, "training length", fontsize=7.5, color=GREY)
    axes[0].set_ylim(0, 105)
    axes[0].set_xlabel("length of the sequence (tokens)")
    axes[0].set_ylabel("values of repeated keys (%)")
    axes[0].set_title("(a) longer contexts than the model was trained on", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].plot(recalls, 100 * once[:, 0], color=RED, lw=1.4, marker="o", ms=3, label="one retrieval")
    axes[1].plot(recalls, 100 * retry[:, 0], color=BLUE, lw=1.4, marker="o", ms=3,
                 label="retrieve again if the model is unsure (at most 3 calls)")
    for r, (a, c) in zip(recalls, retry):
        axes[1].text(r, 100 * a + 2.0, f"{c:.2f}", fontsize=7, ha="center", color=BLUE)
    axes[1].set_ylim(45, 108)
    axes[1].set_xlabel("probability that the retriever finds the fact")
    axes[1].set_ylabel("right answers (%)")
    axes[1].set_title("(b) the model in a system (numbers: calls per question)", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


# ------------------------------------------------------------ 4. reliability
def figure_reliability(save=None):
    """(a) long tasks with and without a verifier; (b) committees."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    steps = np.arange(1, 61)
    for p, color in ((0.90, RED), (0.95, YELLOW), (0.98, BLUE), (0.995, GREEN)):
        axes[0].plot(steps, [task_success(p, T) for T in steps], color=color, lw=1.4, label=f"$p={p}$")
    axes[0].plot(steps, [task_success(0.95, T, 0.8, 2) for T in steps], color=YELLOW, lw=1.4, ls="--",
                 label="$p=0.95$, verifier $d=0.8$")
    axes[0].set_xlabel("steps of the task")
    axes[0].set_ylabel("probability that the task succeeds")
    axes[0].set_title("(a) errors compound; a verifier with retries helps", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    sizes = np.arange(1, 16, 2)
    for rho, color in ((0.0, GREEN), (0.3, BLUE), (0.6, YELLOW), (1.0, RED)):
        axes[1].plot(sizes, [majority(n, 0.7, rho) for n in sizes], color=color, lw=1.4, marker="o", ms=3,
                     label=f"shared errors $\\rho={rho}$")
    axes[1].set_xlabel("agents which vote")
    axes[1].set_ylabel("probability that the majority is right")
    axes[1].set_title("(b) each agent right with probability 0.7", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    floor = entropy_floor()
    model, log = train()
    torch.save(model.state_dict(), "tinylm.pt")
    print(f"Loss on fresh sequences {loss_by_position(model).mean():.4f}; entropy of the source {floor.mean():.4f};"
          f" uniform guessing {math.log(VOCAB):.4f}")
    low = log[log[:, 2] < 0.1, 0]
    print("First logged repeated-value loss below 0.1:", int(low[0]) if len(low) else "none")
    figure_training(model, log, floor, "week12_training.pdf")
    tokens, seen, labels = example_sequence()
    print("Example sequence:", " ".join(labels))
    print("  repeated keys at positions", (2 * np.flatnonzero(seen)).tolist())
    print(f"Layer 2, at a repeated key: mean attention mass on all earlier matching values "
          f"{attention_summary(model):.3f}")
    figure_attention(model, "week12_attention.pdf")
    lengths, by_length, recalls, once, retry = experiment_context(model)
    print("Lookup against the length of the sequence (tokens): right, confidence")
    for n, (a, c) in zip(lengths, by_length):
        print(f"  {2 * n:3d}: {100 * a:5.1f}%  {100 * c:5.1f}%")
    print("The system against the recall of the retriever: one call; up to three calls (calls used)")
    for r, a, b in zip(recalls, once, retry):
        print(f"  recall {r:.1f}: {100 * a[0]:5.1f}%   {100 * b[0]:5.1f}% ({b[1]:.2f})")
    figure_context(lengths, by_length, recalls, once, retry, "week12_context.pdf")
    figure_reliability("week12_reliability.pdf")
