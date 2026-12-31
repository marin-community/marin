import wandb_workspaces.reports.v2 as wr

E, P = "marin-community", "marin_moe"
RUNS = [
    ("mvb-d2048-1-mochi", "#7f7f7f"),
    ("mvb-d2048-2-mxfp8", "#bcbd22"),
    ("mvb-d2048-3-belayarch", "#2a6ccf"),
    ("mvb-d2048-4-belayopt", "#e8590c"),
    ("mvb-d2048-5-simple", "#2ca02c"),
    ("mvb-d2048-6-sqrtd", "#9467bd"),
    ("mvb-d2048-6b-pesafe", "#c5b0d5"),
]
names = ", ".join(f"'{n}'" for n, _ in RUNS)
runset = wr.Runset(E, P, name="mvb-d2048 runs 1-6b", filters=f"Metric('Name') in [{names}]")


def grid(panels):
    return wr.PanelGrid(runsets=[runset], panels=panels, custom_run_colors={n: c for n, c in RUNS})


QUERY_GRADS = [
    ("grad/norm/attn_res_query_final", "final readout"),
    ("grad/norm/kda_blocks.stacked.attn_res_query_attn", "KDA layers, attn queries"),
    ("grad/norm/kda_blocks.stacked.attn_res_query_mlp", "KDA layers, MLP queries"),
    ("grad/norm/stacked_blocks.stacked.attn_res_query_attn", "attention layers, attn queries"),
    ("grad/norm/stacked_blocks.stacked.attn_res_query_mlp", "attention layers, MLP queries"),
]


def query_grad_grid(runs, title):
    """AttnRes pseudo-query grad norms (pre-clip) of one run (or run 6 with its 6b continuation), one line per query
    group."""
    names = ", ".join(f"'{r}'" for r in runs)
    one = wr.Runset(E, P, name=" + ".join(runs), filters=f"Metric('Name') in [{names}]")
    panel = wr.LinePlot(
        title=f"{title}: AttnRes query grad norm",
        y=[k for k, _ in QUERY_GRADS],
        legend_template="${runName}: ${metricName}" if len(runs) > 1 else "${metricName}",
        x="Step",
        layout=wr.Layout(w=24, h=8),
    )
    return wr.PanelGrid(runsets=[one], panels=[panel])


def line(title, y, log_y=False, smooth=0.0, range_y=None):
    kw = dict(title=title, y=y if isinstance(y, list) else [y], x="Step", log_y=log_y)
    if range_y is not None:
        kw["range_y"] = range_y
    if smooth:
        kw.update(smoothing_factor=smooth, smoothing_type="exponential")
    return wr.LinePlot(**kw)


SUMMARY = """
Mochi vs Belay at d2048 x 32 layers, 512 experts, batch 4096 x 4096, 80,680 steps (1.35T tokens), 2 GB200 racks each.
Cumulative changes; details, launch commands and logbook links in [issue #13705](https://github.com/marin-community/marin/issues/13705).

| Run | Change | Final Paloma macro | Final Uncheatable macro |
|---|---|---|---|
| 1 `mvb-d2048-1-mochi` | Mochi hero recipe, bf16 | 2.3060 | 1.7162 |
| 2 `mvb-d2048-2-mxfp8` | + MXFP8 | 2.3102 | 1.7211 |
| 3 `mvb-d2048-3-belayarch` | + Belay architecture (KDA, MLA, Block AttnRes, ReLU² experts), data mix and shuffle | 2.3032 | 1.7142 |
| 4 `mvb-d2048-4-belayopt` | + Belay optimizer (MuonC + AIR + AdamC) | 2.2704 | 1.6868 |
| 5 `mvb-d2048-5-simple` | simplified architecture and optimizer (no shared expert / latent / gated norms, GQA, AttnRes value norm, early LM loss, Polar Express, NorMuon, split clip) | running | running |
| 6 `mvb-d2048-6-sqrtd` | + AttnRes 1/sqrt(D) logit scale, query LR 1x, no query decay, sconv betas 0.95/0.99; faster MXFP8 quantizer | failed at 14.6k (repeated NaNs) | — |
| 6b `mvb-d2048-6b-pesafe` | run 6 from its step-14,600 checkpoint + Newton-Schulz coefficient safety 1.01 (`polar_express_safe`) | running | running |

Runs 1-2 use the hero model code (different metric set); AttnRes panels show runs 3-6b only.
"""

blocks = [
    wr.MarkdownBlock(text=SUMMARY),
    wr.H1(text="Loss"),
    grid([
        line("Train loss", "train/loss", smooth=0.0),
        line("Train loss, log scale", "train/loss", log_y=True, smooth=0.0),
        line("Paloma macro loss", "eval/paloma/macro_loss"),
        line("Uncheatable macro loss", "eval/uncheatable_eval/macro_loss"),
        line("Paloma macro bpb", "eval/paloma/macro_bpb"),
        line("Uncheatable macro bpb", "eval/uncheatable_eval/macro_bpb"),
        line("Eval loss (all sets)", "eval/loss"),
        line("Eval macro loss (all sets)", "eval/macro_loss"),
    ]),
    wr.H1(text="Optimization"),
    grid([
        line("Global gradient norm", "grad/norm/total", log_y=True, smooth=0.0),
        line("Learning rate", "optim/learning_rate"),
        line("Adam learning rate", "optim/adam_lr"),
        line("Matrix (Muon) learning rate", "optim/matrix_lr"),
    ]),
    wr.H1(text="Throughput and memory"),
    grid([
        line("Step time (s)", "throughput/duration", smooth=0.0, range_y=(0, 12)),
        line("MFU", "throughput/mfu", smooth=0.0),
        line("Tokens per second", "throughput/tokens_per_second", smooth=0.0),
        line("Peak memory (GiB)", "memory/peak_gib"),
    ]),
    wr.H1(text="MoE routing"),
    grid([
        line("Dropped assignment fraction", "moe/drop_fraction", smooth=0.0),
        line("Load-balancing loss", "train/router/load_balancing_loss", smooth=0.0),
        line("Router z-loss (logged)", "train/router/z_loss_logging_only", smooth=0.0, log_y=True),
    ]),
    wr.H1(text="Block AttnRes (runs 3-6b)"),
    grid([
        line("Final readout entropy", "train/attn_res/final_entropy", smooth=0.0),
        line("Final readout max weight", "train/attn_res/final_max_weight", smooth=0.0),
        line("Layer 30 MLP-gate query norm", "train/attn_res/query_norm_g61"),
        line("Layer 31 attention-gate query norm", "train/attn_res/query_norm_g62"),
    ]),
]

blocks += [
    wr.H2(text="AttnRes pseudo-query gradient norms, one panel per run"),
    wr.MarkdownBlock(
        text="Pre-clip grad norm of each AttnRes query group: the final readout query, and the attn / MLP gate queries "
        "summed over the KDA layers and over the attention layers. Runs 5-6b clip the queries separately at 0.5 "
        "(runs 3-4 clip them with the whole model at 1.0)."
    ),
    *[
        query_grad_grid(runs, title)
        for runs, title in [
            (["mvb-d2048-3-belayarch"], "Run 3"),
            (["mvb-d2048-4-belayopt"], "Run 4"),
            (["mvb-d2048-5-simple"], "Run 5"),
            (["mvb-d2048-6-sqrtd", "mvb-d2048-6b-pesafe"], "Run 6 (6b from step 14,600)"),
        ]
    ],
]

R56 = ["mvb-d2048-5-simple", "mvb-d2048-6-sqrtd", "mvb-d2048-6b-pesafe"]
r56 = wr.Runset(E, P, name="runs 5, 6, 6b", filters="Metric('Name') in [" + ", ".join(f"'{r}'" for r in R56) + "]")
blocks += [
    wr.H2(text="Final AttnRes query: run 5 vs run 6"),
    wr.MarkdownBlock(
        text="Run 6 divides the AttnRes logits by sqrt(2048) = 45.25, so its effective query is the raw parameter / 45.25 "
        "and the gradient with respect to the effective query is the logged gradient x 45.25. "
        "`train/attn_res/query_norm_g64` already logs the effective norm in both runs, so the first panel below "
        "compares them directly. The figure converts the parameter and gradient norms by hand.\n\n"
        "- **Effective norm: nearly identical.** 0.213 vs 0.214 at step 14k, 0.239 vs 0.237 (6b) at step 18k. "
        "Run 6 grew more slowly in the first 8k steps. Its raw parameter is about 45x larger "
        "(9.8 vs 0.21 at step 14.6k).\n"
        "- **Effective gradient: same order.** Run 6's is about 20% larger and noisier (median 0.73 vs 0.61 at step 14k).\n"
        "- **The update speed is not the same.** Adam's update is scale-free, so a step of size LR on run 6's raw parameter moves "
        "the effective query by LR / 45.25. With run 6's query LR at 1x vs run 5's 0.05x, run 6's effective query "
        "moves 0.44x as fast as run 5's. Run 6 also has no weight decay on it.\n"
        "- **The readouts differ.** At step 18.7k run 5 puts 0.39 on block 7 and 0.35 on the partial (current) block; "
        "run 6b puts 0.40 on block 6, 0.33 on block 7 and 0.22 on the partial block. Run 6's entropy is lower "
        "and its max weight is lower too (0.41 vs 0.43)."
    ),
    # The figure is logged to the figures-only run mvb-d2048-figs; reports don't load images hosted on GitHub.
    wr.PanelGrid(
        runsets=[wr.Runset(E, P, name="figures", filters="Metric('Name') in ['mvb-d2048-figs']")],
        panels=[
            wr.MediaBrowser(
                title="Final AttnRes query, run 5 vs run 6 (run 6 as effective query)",
                media_keys=["figs/final_query_r5_r6"],
                num_columns=1,
                layout=wr.Layout(w=24, h=16),
            )
        ],
    ),
    wr.PanelGrid(
        runsets=[r56],
        panels=[
            wr.LinePlot(title="Effective final-query norm (logged)", y=["train/attn_res/query_norm_g64"], x="Step"),
            wr.LinePlot(title="Final readout entropy", y=["train/attn_res/final_entropy"], x="Step"),
            wr.LinePlot(title="Final readout max weight", y=["train/attn_res/final_max_weight"], x="Step"),
        ],
        custom_run_colors={"mvb-d2048-5-simple": "#2ca02c", "mvb-d2048-6-sqrtd": "#9467bd", "mvb-d2048-6b-pesafe": "#c5b0d5"},
    ),
]

URL = "https://wandb.ai/marin-community/marin_moe/reports/mvb-d2048-Mochi-vs-Belay-runs-1-6--VmlldzoxODQ5MDU4Mw"
report = wr.Report.from_url(URL)
report.blocks = blocks
report.description = "All d2048 runs of #13705 (1-6 and 6b): losses, evals, optimization, throughput, routing and AttnRes."
report.save()
print(report.url)
