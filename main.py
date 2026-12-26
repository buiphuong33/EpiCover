#!/usr/bin/env python3
"""
Main training script for EpiCoverBase model.
This script provides comprehensive argument parsing and training functionality.
"""

import argparse
import torch
from pathlib import Path

from bce.utils.trainer import Trainer
from bce.utils.tools import set_seed
from bce.utils.results import evaluate_model

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train EpiCoverBase model for epitope prediction")
    
    # Basic arguments
    parser.add_argument("--device_id", type=int, default=0, help="GPU device ID to use")
    parser.add_argument("--mixed_precision", action="store_true", help="Use mixed precision training")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    
    # Mode
    parser.add_argument("--mode", type=str, default="train", choices=["train", "finetune", "eval", "k_optimization"], help="Mode to run the model")
    
    # Finetune arguments
    parser.add_argument("--finetune_model_path", type=str, default=None, help="Path to pretrained model for finetuning")
    parser.add_argument("--timestamp", type=str, default=None, help="Timestamp for experiment naming")
    
    # Training arguments
    parser.add_argument("--batch_size", type=int, default=64, help="Training batch size")
    parser.add_argument("--num_epoch", type=int, default=120, help="Number of training epochs")
    
    # Evaluation arguments
    parser.add_argument("--eval", action="store_true", help="Only run evaluation, skip training")
    parser.add_argument("--model_path", type=str, default=None, help="Path to model for evaluation")
    parser.add_argument("--radius", type=float, default=20.0,
                        help="Coverage radius in Angstrom. 20 rather than 18: swept over "
                             "14/16/18/20/22/24 at inference on one checkpoint, then confirmed "
                             "paired on five splits (+0.0051 AUPRC, 5/5). It also matches the "
                             "20 A span of the squared-distance clamp at 400.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"], help="Split to evaluate on")
    parser.add_argument("--best_threshold", type=float, default=None, help="Threshold for binary classification metrics")
    parser.add_argument("--k", type=int, default=7, help="Number of models to average")
    parser.add_argument("--eval_antigens", type=str, nargs="+", default=None, help="Custom list of antigens to evaluate (format: pdb_chain, e.g., 1A0O_A 1BVK_B)")
    
    # K optimization arguments
    parser.add_argument("--k_list", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7], help="List of k values to test for optimization")
    parser.add_argument("--val_antigens_file", type=str, default=None, help="Path to file containing validation antigen IDs (one per line: pdb_chain)")
    parser.add_argument("--optimization_metric", type=str, default="mcc", choices=["mcc", "f1", "auprc"], help="Metric to optimize for k selection")
    
    # Data arguments
    parser.add_argument("--radii", type=int, nargs="+", default=[16, 18, 20], help="Spherical radii for graph construction")
    parser.add_argument("--val", action="store_true", help="Use separate validation set (otherwise combine train+val)")
    parser.add_argument("--undersample", type=float, default=0.5, help="Undersampling ratio for training data")
    parser.add_argument("--zero_ratio", type=float, default=0.3, help="Ratio to downsample graphs with recall=0 (0.3 means keep 30%)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for binary classification metrics")
    
    # Optimizer arguments
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay for optimizer")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Maximum gradient norm for clipping")
    
    # Scheduler arguments
    parser.add_argument("--scheduler_type", type=str, default="cosine_restart", choices=["cosine", "cosine_restart", "step", "exponential", "one_cycle"], help="Type of learning rate scheduler")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="Warmup ratio for scheduler")
    parser.add_argument("--warmup_type", type=str, default="linear", choices=["linear", "exponential"], help="Type of warmup")
    parser.add_argument("--eta_min", type=float, default=1e-6, help="Minimum learning rate for cosine scheduler")
    parser.add_argument("--T_mult", type=int, default=2, help="T_mult parameter for cosine restart scheduler")
    parser.add_argument("--rounds", type=int, default=5, help="Number of rounds for cosine restart scheduler")
    parser.add_argument("--decay_steps", type=int, default=3, help="Number of decay steps for step scheduler")

    # Model architecture arguments
    parser.add_argument("--in_dim", type=int, default=2560, help="Input feature dimension (ESM embedding size)")
    parser.add_argument("--encoder", type=str, default="esmc", choices=["esmc", "esm2"], help="Encoder type")
    parser.add_argument("--node_dims", type=int, nargs="+", default=[512, 256, 256], help="Node feature dimensions for EGNN layers")
    parser.add_argument("--edge_dim", type=int, default=32, help="Edge feature dimension")
    parser.add_argument("--dropout", type=float, default=0.4, help="Dropout rate")
    parser.add_argument("--activation", type=str, default="gelu", choices=["relu", "leaky_relu", "gelu", "silu", "tanh"], help="Activation function")
    parser.add_argument("--coords_agg", type=str, default="mean", choices=["mean", "sum", "max"], help="Coordinate aggregation method")
    
    # Global predictor
    parser.add_argument("--pooling", type=str, default="attention", choices=["attention", "add"], help="Pooling method for global predictor")
    
    # Node classifier
    parser.add_argument("--fusion_type", type=str, default="concat", choices=["concat", "add"], help="Fusion type for node classifier")
    parser.add_argument("--node_layers", type=int, default=2, help="Number of layers for node classifier")
    parser.add_argument("--out_dropout", type=float, default=0.2, help="Dropout rate for output layer")
    
    # Loss function arguments
    parser.add_argument("--region_loss_type", type=str, default="mse", choices=["dual", "mse", "combined", "rank", "region_nnpu"], help="Type of loss for graph-level prediction")
    parser.add_argument("--group_batches", action="store_true", help="Batch regions by antigen (required for --region_loss_type rank)")
    parser.add_argument("--regions_per_protein", type=int, default=8, help="Regions sampled per antigen when --group_batches is set")
    parser.add_argument("--no_egnn", action="store_false", dest="use_egnn", help="Ablate the EGNN stack entirely (the model keeps it by default; there was no way to turn it off from the CLI before)")
    parser.add_argument("--egnn_dist_clamp", type=float, default=100.0, help="Upper bound on squared edge distance inside EGNN. The default 100 means 10A, which saturates 85%% of edges here; 400 covers the full 20A range of the RBF edge features")

    # Four graph/EGNN repairs, each measured on the trained model and each off
    # by default so an unflagged run reproduces earlier results exactly.
    parser.add_argument("--egnn_no_coord_norm", action="store_true", help="Drop InstanceNorm on the EGNN coordinates. Measured: it collapses squared edge distance from a median of 281 to 5.4 after layer 0, putting every edge under --egnn_dist_clamp and disabling the geometric span in all layers but the first")
    parser.add_argument("--region_attn_scope", choices=["both","region"], default="both",
                        help="'region' lets the attended embedding reach only the "
                             "region head; the node head keeps the un-attended one, "
                             "since forcing p_ij to differ between regions was "
                             "measured to cost AP")
    parser.add_argument("--region_attn_heads", type=int, default=4)
    parser.add_argument("--region_attn_inner", type=int, default=512)
    parser.add_argument("--region_target", choices=["recall","precision","count"], default="recall",
                        help="region head target. 'recall' is normalised by the "
                             "antigen's total epitope count, a denominator the region "
                             "cannot see; 'precision' is local to the region")
    parser.add_argument("--region_attn", action="store_true",
                        help="let the regions of one antigen attend to each other "
                             "before either head reads the pooled embedding. Requires "
                             "--group_batches so an antigen's regions share a batch")
    parser.add_argument("--surfgeom", action="store_true",
                        help="EpiCover-G: add explicit surface-shape descriptors "
                             "(protrusion, multi-scale neighbour counts, local "
                             "curvature, depth) as node features. ESM-C is "
                             "sequence-only and the EGNN was measured not to "
                             "recover these")
    parser.add_argument("--node_subsample", type=float, default=1.0,
                        help="fraction of each region graph's nodes kept in the node "
                             "loss; 1/29 supervises each residue about once per epoch")
    parser.add_argument("--egnn_node_agg", choices=["sum", "mean"], default="sum", help="Aggregation over incident edges in the node update. Regions are complete graphs of 19-41 nodes, so a sum scales with region size by about 2.2x")
    parser.add_argument("--fix_posenc", action="store_true", help="Build the edge positional encoding from true sequence separation instead of the residue's rank within the region. Measured: the rank correlates with separation at only 0.585, and 80%% of residue pairs get a different encoding per region")
    parser.add_argument("--region_graph", choices=["complete", "radius"], default="complete", help="Connectivity inside a region. Regions are complete graphs, so one layer already connects every pair and depth adds no receptive field; 'radius' sparsifies to contacts within --region_graph_r")
    parser.add_argument("--region_graph_r", type=float, default=10.0, help="Contact radius in Angstrom when --region_graph radius")
    parser.add_argument("--egnn_dist_rbf", action="store_true", help="Replace the clamped squared-distance edge feature with an RBF basis over distance. Measured edge lengths reach 43.7A, so dist_clamp=400 still saturates 31.7%% of edges")
    parser.add_argument("--egnn_rbf_max", type=float, default=44.0, help="Upper end of the RBF centres in Angstrom; 44 covers the longest measured edge")
    parser.add_argument("--egnn_rbf_count", type=int, default=16, help="Number of RBF centres for the dynamic distance feature")
    parser.add_argument("--split_seed", type=int, default=None, help="Seed for the 80/20 protein split only. Defaults to --seed. Setting it lets several models share one split while differing in initialisation, which is what an honest ensemble needs: otherwise each model's val proteins sit in the others' training data.")
    parser.add_argument("--region_pu_prior", type=float, default=0.594, help="Class prior for --region_loss_type region_nnpu. 0.594 = observed 53.0%% positive regions / 0.893 region-level label coverage")
    parser.add_argument("--pu_prior", type=float, default=0.275, help="Class prior for --node_loss_type nnpu. 0.275 is estimated from the labelling-coverage curve (observed 13.2%% positives in regions / coverage 0.481), not guessed")
    parser.add_argument("--node_smooth_weight", type=float, default=0.0, help="Weight of the spatial consistency penalty on node predictions (0 disables it)")
    parser.add_argument("--node_smooth_type", type=str, default="tv", choices=["tv", "mse"], help="Total variation keeps patch boundaries sharp; mse smooths them")
    parser.add_argument("--dssp", action="store_true",
                        help="Replace the dihedral embedding and the RSA scalar with "
                             "per-residue DSSP descriptors: 3-state secondary structure, "
                             "RSA, and sin/cos of phi, psi and omega. Secondary structure "
                             "is the only genuinely new quantity -- the other two are what "
                             "--dssp replaces -- and it comes from biotite's CA-based "
                             "P-SEA, not the mkdssp binary, so it is 3-state not 8-state. "
                             "Needs experiments/make_dssp.py run first")
    parser.add_argument("--ablate", type=str, default="none", choices=["none","dssp","esmc"],
                        help="Remove one component while keeping every layer in place: "
                             "'dssp' drops the structural descriptors, 'esmc' zeroes the "
                             "projected protein-language embedding. Use --no_egnn to ablate "
                             "the graph backbone instead")
    parser.add_argument("--gnn_type", type=str, default="egnn", choices=["egnn", "gat"],
                        help="Backbone in the per-region graph. 'gat' swaps the EGNN layers "
                             "for GATv2 attention over the same edges, with the clamped "
                             "distance passed as an edge feature so both see the same "
                             "geometry; coordinates are then not updated")
    parser.add_argument("--gat_heads", type=int, default=4,
                        help="Attention heads when --gnn_type gat; must divide the node dims")
    parser.add_argument("--region_div_weight", type=float, default=0.0,
                        help="Weight of the anti-degeneracy penalty on the within-residue "
                             "spread of p_ij across the regions covering that residue "
                             "(0 disables it). Measured spread is only ~0.021, which is why "
                             "re-weighting the cover has nothing to re-weight; needs "
                             "--group_batches so an antigen's regions share a batch")
    parser.add_argument("--region_div_target", type=float, default=0.10,
                        help="Within-residue std of p_ij at which the anti-degeneracy hinge "
                             "reaches zero; the penalty only pushes up below this")
    parser.add_argument("--region_div_train_pass", action="store_true",
                        help="Compute the anti-degeneracy term on the training-mode pass "
                             "instead of a dropout-free one. At dropout 0.4 the "
                             "within-residue spread is 0.092 in training mode against "
                             "0.021 in eval mode, so the hinge is then paid by mask noise; "
                             "kept only to reproduce that confound")
    parser.add_argument("--region_div_log", action="store_true",
                        help="Measure and log the within-residue spread of p_ij without "
                             "penalising it, for a weight=0 control run")
    parser.add_argument("--region_head", type=str, default="branch", choices=["branch", "node_agg"], help="How the region score is produced: 'branch' = stock attention-pooled head, 'node_agg' = pooled from the node head")
    parser.add_argument("--node_head", type=str, default="independent", choices=["independent", "cover_attn"],
                        help="How residues are scored: 'independent' = stock, one prediction per (region, residue); "
                             "'cover_attn' = attend over every region covering the residue, one prediction per residue")
    parser.add_argument("--cover_dropout", type=float, default=0.1, help="Dropout inside the cover-attention block")
    parser.add_argument("--low_mem", action="store_true", help="Select train/val graphs from cache metadata before loading features (much lower peak RAM)")
    parser.add_argument("--rank_sigma", type=float, default=1.0, help="Slope of the pairwise ranking loss")
    parser.add_argument("--node_loss_type", type=str, default="focal", choices=["focal", "bce", "nnpu"], help="Type of loss for node-level prediction")
    parser.add_argument("--node_loss_weight", type=float, default=0.5, help="Weight for node-level loss")
    parser.add_argument("--region_weight", type=float, default=1.0, help="Weight for region-level loss")
    parser.add_argument("--consistency_weight", type=float, default=0.3, help="Weight for consistency loss")
    parser.add_argument("--consistency_type", type=str, default="mse", choices=["none", "mse"], help="Type of consistency loss")
    parser.add_argument("--label_smoothing", type=float, default=0.1, help="Label smoothing factor")
    
    # Node-level loss arguments
    parser.add_argument("--alpha", type=float, default=2.0, help="Alpha parameter for weighted MSE loss")
    parser.add_argument("--gamma", type=float, default=2.0, help="Gamma parameter for focal loss")
    parser.add_argument("--pos_weight", type=float, default=8.0, help="Positive class weight for BCE loss")
    
    # Region-level loss arguments
    parser.add_argument("--reg_weight", type=float, default=10.0, help="Weight for regression loss")
    parser.add_argument("--gamma_high_cls", type=float, default=2.0, help="Gamma for high class loss")
    parser.add_argument("--cls_type", type=str, default="bce", choices=["bce", "kl"], help="Type of classification loss")
    parser.add_argument("--regression_type", type=str, default="smooth_l1", choices=["smooth_l1", "mse"], help="Type of regression loss")
    parser.add_argument("--weight_mode", type=str, default="exp", choices=["exp", "linear"], help="Weighting mode for MSE loss")
    
    # GradNorm arguments
    parser.add_argument("--gradnorm", action="store_true", default=True, help="Enable GradNorm for dynamic loss balancing")
    parser.add_argument("--no_gradnorm", action="store_false", dest="gradnorm", help="Disable GradNorm")
    parser.add_argument("--gradnorm_alpha", type=float, default=2.0, help="GradNorm balancing parameter (controls the strength of balancing)")
    parser.add_argument("--gradnorm_update_freq", type=int, default=10, help="Frequency of GradNorm weight updates (in batches)")
    
    return parser.parse_args()

def main():
    """Main training function."""
    # Parse arguments
    args = parse_args()
    
    set_seed(args.seed)
    
    if args.mode == "eval":
        results = evaluate_model(
            model_path=args.model_path,
            device_id=args.device_id,
            radius=args.radius,
            threshold=args.best_threshold,
            k=args.k,
            verbose=True,
            split=args.split,
            encoder=args.encoder,
        )

        print(f"AUPRC: {results['probability_metrics']['auprc']:.4f}")
        print(f"AUROC: {results['probability_metrics']['auroc']:.4f}")

        print(f"Voted F1: {results['voted_metrics']['f1']:.4f}")

        print(f"Total proteins: {results['overall_stats']['num_proteins']}")
    
    elif args.mode == "finetune":
        # Finetune
        print("[INFO] Finetuning...")
        if args.finetune_model_path is not None:
            args.timestamp = args.finetune_model_path.split("/")[-2]
        trainer = Trainer(args)
        trainer.finetune(args.finetune_model_path)
        
    elif args.mode == "train":
        # Training
        print("=" * 60)
        print("EpiCoverBase Model Training")
        print("=" * 60)
        print(f"Device: cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
        print(f"Batch size: {args.batch_size}")
        print(f"Learning rate: {args.lr}")
        print(f"Epochs: {args.num_epoch}")
        print(f"Patience: {args.patience}")
        print(f"Node dimensions: {args.node_dims}")
        print(f"Radii: {args.radii}")
        print(f"Mixed precision: {args.mixed_precision}")
        print(f"Validation split: {'Enabled (8:2 train/val)' if args.val else 'Disabled (use test as val)'}")
        if args.val:
            print(f"K optimization: Enabled (will test k=[1,2,3,4,5,6,7] on validation set)")
        else:
            print(f"K optimization: Disabled (using default k={args.k})")
        if args.region_loss_type == "combined":
            print(f"Region loss: {args.region_loss_type}, with {args.cls_type} classification and {args.regression_type} regression")
        else:
            print(f"Region loss: {args.region_loss_type}")
        print(f"Node loss: {args.node_loss_type}")
        print(f"Scheduler: {args.scheduler_type}")
        if args.gradnorm:
            print(f"GradNorm: Enabled (alpha={args.gradnorm_alpha}, update_freq={args.gradnorm_update_freq})")
        else:
            print(f"GradNorm: Disabled")
        print(f"Model Config:")
        print(f"Encoder: {args.encoder}")
        print("=" * 60)
        
        # get_model matches arguments to the model's __init__ by name, so the
        # store_true flag has to be turned back into the positive parameter.
        args.egnn_coord_norm = not args.egnn_no_coord_norm
        # The dataset is instantiated from several places inside the data
        # module, so the graph repairs are handed over once, here.
        from bce.data import data as _bce_data
        import bce.data.utils as _bce_utils
        _bce_utils.SURFGEOM_ENABLED = args.surfgeom
        _bce_utils.DSSP_ENABLED = args.dssp
        _bce_data.GRAPH_FIX.update(
            surfgeom=args.surfgeom,
            dssp=args.dssp,
            fix_posenc=args.fix_posenc,
            region_graph=args.region_graph,
            region_graph_r=args.region_graph_r,
        )
        print(f"Graph: posenc={'sequence' if args.fix_posenc else 'region-rank'}, "
              f"edges={args.region_graph}"
              + (f" r={args.region_graph_r}" if args.region_graph == 'radius' else '')
              + f", coord_norm={args.egnn_coord_norm}, node_agg={args.egnn_node_agg}")

        # Initialize trainer
        trainer = Trainer(args)
        
        print("[INFO] Starting training...")
        trainer.train()
        
        print(f"\n[INFO] Training completed!")
        print(f"[INFO] Models saved to: {trainer.model_dir}")
        print(f"[INFO] Results saved to: {trainer.results_dir}")
    else:
        raise ValueError(f"Invalid mode: {args.mode}")

if __name__ == "__main__":
    main()
    
    
