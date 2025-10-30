"""
Visualization Script for Retargeting Evaluation Results

This script creates visualizations from evaluation results:
- Error distribution plots
- Per-body error comparison
- Temporal error analysis
- Summary statistics

Usage:
    python scripts/visualize_evaluation_results.py --results_file <path_to_results.json> --output_dir <path_to_plots>
"""

import argparse
import json
import os
from typing import Dict, List
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
from rich import print


def plot_error_distributions(results: Dict, output_dir: str):
    """
    Plot histograms of position and orientation errors.
    
    Args:
        results: Evaluation results dictionary
        output_dir: Directory to save plots
    """
    if "per_sequence_results" in results:
        # Dataset results
        all_mpe = []
        all_moe = []
        
        for seq_result in results["per_sequence_results"]:
            if seq_result["overall_stats"]:
                all_mpe.append(seq_result["overall_stats"]["mean_position_error"])
                all_moe.append(seq_result["overall_stats"]["mean_orientation_error_deg"])
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Position error histogram
        axes[0].hist(all_mpe, bins=30, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('Mean Position Error (m)')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Distribution of Mean Position Errors')
        axes[0].axvline(np.mean(all_mpe), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(all_mpe):.4f}m')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Orientation error histogram
        axes[1].hist(all_moe, bins=30, edgecolor='black', alpha=0.7, color='orange')
        axes[1].set_xlabel('Mean Orientation Error (°)')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Distribution of Mean Orientation Errors')
        axes[1].axvline(np.mean(all_moe), color='red', linestyle='--',
                       label=f'Mean: {np.mean(all_moe):.2f}°')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'error_distributions.png'), dpi=300)
        plt.close()
        
        print(f"[green]Saved error distribution plot to {output_dir}/error_distributions.png[/green]")


def plot_per_body_errors(results: Dict, output_dir: str):
    """
    Plot per-body error comparison.
    
    Args:
        results: Evaluation results dictionary
        output_dir: Directory to save plots
    """
    # Get single sequence or aggregate dataset results
    if "per_body_stats" in results:
        per_body_stats = results["per_body_stats"]
    elif "per_sequence_results" in results and results["per_sequence_results"]:
        # Aggregate across all sequences
        all_body_stats = {}
        for seq_result in results["per_sequence_results"]:
            for body, stats in seq_result["per_body_stats"].items():
                if body not in all_body_stats:
                    all_body_stats[body] = {"pos": [], "ori": []}
                all_body_stats[body]["pos"].append(stats["position_error_mean"])
                all_body_stats[body]["ori"].append(stats["orientation_error_mean_deg"])
        
        per_body_stats = {
            body: {
                "position_error_mean": np.mean(data["pos"]),
                "position_error_std": np.std(data["pos"]),
                "orientation_error_mean_deg": np.mean(data["ori"]),
                "orientation_error_std_deg": np.std(data["ori"]),
            }
            for body, data in all_body_stats.items()
        }
    else:
        print("[yellow]No per-body statistics found[/yellow]")
        return
    
    # Sort bodies by position error
    sorted_bodies = sorted(per_body_stats.items(), 
                          key=lambda x: x[1]["position_error_mean"],
                          reverse=True)
    
    body_names = [body for body, _ in sorted_bodies]
    pos_errors = [stats["position_error_mean"] for _, stats in sorted_bodies]
    pos_stds = [stats["position_error_std"] for _, stats in sorted_bodies]
    ori_errors = [stats["orientation_error_mean_deg"] for _, stats in sorted_bodies]
    ori_stds = [stats["orientation_error_std_deg"] for _, stats in sorted_bodies]
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Position errors
    y_pos = np.arange(len(body_names))
    axes[0].barh(y_pos, pos_errors, xerr=pos_stds, alpha=0.7, capsize=3)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(body_names, fontsize=8)
    axes[0].set_xlabel('Position Error (m)')
    axes[0].set_title('Per-Body Position Errors')
    axes[0].grid(True, alpha=0.3, axis='x')
    axes[0].invert_yaxis()
    
    # Orientation errors
    axes[1].barh(y_pos, ori_errors, xerr=ori_stds, alpha=0.7, color='orange', capsize=3)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(body_names, fontsize=8)
    axes[1].set_xlabel('Orientation Error (°)')
    axes[1].set_title('Per-Body Orientation Errors')
    axes[1].grid(True, alpha=0.3, axis='x')
    axes[1].invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_body_errors.png'), dpi=300)
    plt.close()
    
    print(f"[green]Saved per-body error plot to {output_dir}/per_body_errors.png[/green]")


def plot_sequence_comparison(results: Dict, output_dir: str):
    """
    Plot comparison across different sequences.
    
    Args:
        results: Evaluation results dictionary (must be dataset results)
        output_dir: Directory to save plots
    """
    if "per_sequence_results" not in results:
        print("[yellow]No sequence comparison available for single file results[/yellow]")
        return
    
    sequence_names = []
    mpe_values = []
    moe_values = []
    
    for seq_result in results["per_sequence_results"]:
        if seq_result["overall_stats"]:
            seq_name = os.path.basename(seq_result["bvh_file"]).replace(".bvh", "")
            sequence_names.append(seq_name)
            mpe_values.append(seq_result["overall_stats"]["mean_position_error"])
            moe_values.append(seq_result["overall_stats"]["mean_orientation_error_deg"])
    
    # Sort by position error
    sorted_indices = np.argsort(mpe_values)[::-1]
    sequence_names = [sequence_names[i] for i in sorted_indices]
    mpe_values = [mpe_values[i] for i in sorted_indices]
    moe_values = [moe_values[i] for i in sorted_indices]
    
    # Limit to top 20 for readability
    if len(sequence_names) > 20:
        sequence_names = sequence_names[:20]
        mpe_values = mpe_values[:20]
        moe_values = moe_values[:20]
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    y_pos = np.arange(len(sequence_names))
    
    # Position errors
    axes[0].barh(y_pos, mpe_values, alpha=0.7)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(sequence_names, fontsize=8)
    axes[0].set_xlabel('Mean Position Error (m)')
    axes[0].set_title('Top 20 Sequences by Position Error')
    axes[0].grid(True, alpha=0.3, axis='x')
    axes[0].invert_yaxis()
    
    # Orientation errors
    axes[1].barh(y_pos, moe_values, alpha=0.7, color='orange')
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(sequence_names, fontsize=8)
    axes[1].set_xlabel('Mean Orientation Error (°)')
    axes[1].set_title('Top 20 Sequences by Orientation Error')
    axes[1].grid(True, alpha=0.3, axis='x')
    axes[1].invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'sequence_comparison.png'), dpi=300)
    plt.close()
    
    print(f"[green]Saved sequence comparison plot to {output_dir}/sequence_comparison.png[/green]")


def create_summary_report(results: Dict, output_dir: str):
    """
    Create a text summary report.
    
    Args:
        results: Evaluation results dictionary
        output_dir: Directory to save report
    """
    report_path = os.path.join(output_dir, 'evaluation_summary.txt')
    
    with open(report_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("MOTION RETARGETING EVALUATION SUMMARY\n")
        f.write("=" * 80 + "\n\n")
        
        if "dataset_statistics" in results:
            # Dataset results
            stats = results["dataset_statistics"]
            f.write("DATASET STATISTICS\n")
            f.write("-" * 80 + "\n")
            f.write(f"Number of sequences: {stats['num_sequences']}\n")
            f.write(f"Total frames: {stats['total_frames']}\n")
            f.write(f"Mean Position Error: {stats['mean_position_error']:.4f} m "
                   f"(± {stats['std_position_error']:.4f} m)\n")
            f.write(f"Mean Orientation Error: {stats['mean_orientation_error_deg']:.2f}° "
                   f"(± {stats['std_orientation_error_deg']:.2f}°)\n\n")
            
            # Top 5 best and worst sequences
            all_sequences = []
            for seq_result in results["per_sequence_results"]:
                if seq_result["overall_stats"]:
                    all_sequences.append({
                        "name": os.path.basename(seq_result["bvh_file"]),
                        "mpe": seq_result["overall_stats"]["mean_position_error"],
                        "moe": seq_result["overall_stats"]["mean_orientation_error_deg"]
                    })
            
            all_sequences.sort(key=lambda x: x["mpe"])
            
            f.write("TOP 5 BEST SEQUENCES (by position error)\n")
            f.write("-" * 80 + "\n")
            for i, seq in enumerate(all_sequences[:5], 1):
                f.write(f"{i}. {seq['name']}: MPE={seq['mpe']:.4f}m, MOE={seq['moe']:.2f}°\n")
            
            f.write("\nTOP 5 WORST SEQUENCES (by position error)\n")
            f.write("-" * 80 + "\n")
            for i, seq in enumerate(all_sequences[-5:][::-1], 1):
                f.write(f"{i}. {seq['name']}: MPE={seq['mpe']:.4f}m, MOE={seq['moe']:.2f}°\n")
        
        else:
            # Single sequence results
            f.write("SINGLE SEQUENCE EVALUATION\n")
            f.write("-" * 80 + "\n")
            f.write(f"File: {results['bvh_file']}\n")
            f.write(f"Robot: {results['robot']}\n")
            f.write(f"Number of frames: {results['num_frames']}\n\n")
            
            if results["overall_stats"]:
                stats = results["overall_stats"]
                f.write("OVERALL STATISTICS\n")
                f.write("-" * 80 + "\n")
                f.write(f"Mean Position Error: {stats['mean_position_error']:.4f} m "
                       f"(± {stats['std_position_error']:.4f} m)\n")
                f.write(f"Max Position Error: {stats['max_position_error']:.4f} m\n")
                f.write(f"Mean Orientation Error: {stats['mean_orientation_error_deg']:.2f}° "
                       f"(± {stats['std_orientation_error_deg']:.2f}°)\n")
                f.write(f"Max Orientation Error: {stats['max_orientation_error_deg']:.2f}°\n\n")
            
            # Per-body details
            if results["per_body_stats"]:
                f.write("PER-BODY STATISTICS\n")
                f.write("-" * 80 + "\n")
                sorted_bodies = sorted(results["per_body_stats"].items(),
                                     key=lambda x: x[1]["position_error_mean"],
                                     reverse=True)
                for body, stats in sorted_bodies:
                    f.write(f"\n{body} -> {results['body_mapping'][body]}\n")
                    f.write(f"  Position Error: {stats['position_error_mean']:.4f} m "
                           f"(± {stats['position_error_std']:.4f} m)\n")
                    f.write(f"  Orientation Error: {stats['orientation_error_mean_deg']:.2f}° "
                           f"(± {stats['orientation_error_std_deg']:.2f}°)\n")
    
    print(f"[green]Saved summary report to {report_path}[/green]")


def main():
    parser = argparse.ArgumentParser(description="Visualize retargeting evaluation results")
    parser.add_argument("--results_file", type=str, required=True,
                       help="Path to evaluation results JSON file")
    parser.add_argument("--output_dir", type=str, default="evaluation_plots",
                       help="Directory to save plots")
    
    args = parser.parse_args()
    
    # Load results
    with open(args.results_file, 'r') as f:
        results = json.load(f)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"[bold cyan]Generating visualizations...[/bold cyan]")
    
    # Generate plots
    plot_error_distributions(results, args.output_dir)
    plot_per_body_errors(results, args.output_dir)
    plot_sequence_comparison(results, args.output_dir)
    create_summary_report(results, args.output_dir)
    
    print(f"\n[bold green]All visualizations saved to {args.output_dir}/[/bold green]")


if __name__ == "__main__":
    main()

