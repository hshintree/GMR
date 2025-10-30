"""
Evaluation Pipeline for Motion Retargeting Quality Assessment

This script evaluates retargeting quality by computing:
1. Mean Position Error (MPE): Average Euclidean distance between target and achieved body positions
2. Mean Orientation Error (MOE): Average angular distance between target and achieved body orientations

Usage:
    python scripts/evaluate_retargeting.py --bvh_file <path_to_bvh> --robot unitree_g1 --save_results <path_to_results.json>
    
    Or for batch evaluation:
    python scripts/evaluate_retargeting.py --bvh_folder <path_to_lafan1> --robot unitree_g1 --save_results <path_to_results.json>
"""

import argparse
import json
import os
import pathlib
from typing import Dict, List, Tuple
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm
from rich import print
from rich.table import Table
from rich.console import Console

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting.kinematics_model import KinematicsModel
from general_motion_retargeting.utils.lafan1 import load_bvh_file


def quaternion_angular_distance(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    Compute angular distance between two quaternions in radians.
    
    Args:
        q1: Quaternion array of shape (..., 4) in wxyz format
        q2: Quaternion array of shape (..., 4) in wxyz format
    
    Returns:
        Angular distance in radians, shape (...)
    """
    # Convert wxyz to xyzw for scipy
    q1_xyzw = q1[..., [1, 2, 3, 0]]
    q2_xyzw = q2[..., [1, 2, 3, 0]]
    
    # Compute relative rotation
    r1 = R.from_quat(q1_xyzw)
    r2 = R.from_quat(q2_xyzw)
    
    # Compute angular distance
    relative = r1.inv() * r2
    angle = relative.magnitude()
    
    return angle


def compute_body_positions_orientations(
    retargeter: GMR,
    qpos: np.ndarray,
    body_names: List[str]
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Compute body positions and orientations from robot qpos using MuJoCo forward kinematics.
    
    Args:
        retargeter: GMR instance with loaded model
        qpos: Robot configuration (root_pos, root_rot, dof_pos)
        body_names: List of body names to extract
    
    Returns:
        Tuple of (body_positions_dict, body_orientations_dict)
    """
    model = retargeter.model
    data = mj.MjData(model)
    
    # Set configuration
    data.qpos[:] = qpos
    
    # Forward kinematics
    mj.mj_forward(model, data)
    
    body_positions = {}
    body_orientations = {}
    
    for body_name in body_names:
        body_id = retargeter.robot_body_names.get(body_name)
        if body_id is not None:
            # Get position
            body_positions[body_name] = data.xpos[body_id].copy()
            
            # Get orientation (convert rotation matrix to quaternion)
            rot_mat = data.xmat[body_id].reshape(3, 3)
            quat_xyzw = R.from_matrix(rot_mat).as_quat()
            # Convert to wxyz
            quat_wxyz = np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]])
            body_orientations[body_name] = quat_wxyz
    
    return body_positions, body_orientations


def evaluate_single_frame(
    human_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    robot_body_pos: Dict[str, np.ndarray],
    robot_body_rot: Dict[str, np.ndarray],
    body_mapping: Dict[str, str]
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Evaluate position and orientation errors for a single frame.
    
    Args:
        human_data: Dictionary of human body data {body_name: (pos, rot)}
        robot_body_pos: Dictionary of robot body positions
        robot_body_rot: Dictionary of robot body orientations
        body_mapping: Mapping from robot body names to human body names
    
    Returns:
        Tuple of (position_errors_dict, orientation_errors_dict)
    """
    position_errors = {}
    orientation_errors = {}
    
    for robot_body, human_body in body_mapping.items():
        if robot_body in robot_body_pos and human_body in human_data:
            # Position error (Euclidean distance)
            human_pos, human_rot = human_data[human_body]
            robot_pos = robot_body_pos[robot_body]
            
            pos_error = np.linalg.norm(robot_pos - human_pos)
            position_errors[robot_body] = pos_error
            
            # Orientation error (angular distance)
            robot_rot = robot_body_rot[robot_body]
            ori_error = quaternion_angular_distance(robot_rot, human_rot)
            orientation_errors[robot_body] = ori_error
    
    return position_errors, orientation_errors


def get_body_mapping_from_ik_config(retargeter: GMR) -> Dict[str, str]:
    """
    Extract body mapping from IK config (robot_body -> human_body).
    
    Args:
        retargeter: GMR instance with loaded IK config
    
    Returns:
        Dictionary mapping robot body names to human body names
    """
    body_mapping = {}
    
    # From ik_match_table1
    for robot_body, entry in retargeter.ik_match_table1.items():
        human_body = entry[0]  # First element is human body name
        body_mapping[robot_body] = human_body
    
    # From ik_match_table2
    for robot_body, entry in retargeter.ik_match_table2.items():
        human_body = entry[0]
        body_mapping[robot_body] = human_body
    
    return body_mapping


def evaluate_motion_sequence(
    bvh_file: str,
    robot: str,
    format: str = "lafan1",
    verbose: bool = False
) -> Dict:
    """
    Evaluate retargeting quality for a complete motion sequence.
    
    Args:
        bvh_file: Path to BVH file
        robot: Robot name
        format: BVH format (lafan1 or nokov)
        verbose: Print detailed progress
    
    Returns:
        Dictionary with evaluation results
    """
    # Load BVH data
    human_data_frames, actual_human_height = load_bvh_file(bvh_file, format=format)
    
    # Initialize retargeter
    retargeter = GMR(
        src_human=f"bvh_{format}",
        tgt_robot=robot,
        actual_human_height=actual_human_height,
        verbose=False
    )
    
    # Get body mapping
    body_mapping = get_body_mapping_from_ik_config(retargeter)
    
    # Storage for errors
    all_position_errors = {body: [] for body in body_mapping.keys()}
    all_orientation_errors = {body: [] for body in body_mapping.keys()}
    
    # Process each frame
    iterator = tqdm(human_data_frames, desc=f"Evaluating {os.path.basename(bvh_file)}") if verbose else human_data_frames
    
    for frame_idx, human_data in enumerate(iterator):
        # Retarget
        qpos = retargeter.retarget(human_data)
        
        # Get robot body positions and orientations
        robot_body_pos, robot_body_rot = compute_body_positions_orientations(
            retargeter, qpos, list(body_mapping.keys())
        )
        
        # Get scaled human data (what the retargeter actually targets)
        scaled_human_data = retargeter.scaled_human_data
        
        # Evaluate frame
        pos_errors, ori_errors = evaluate_single_frame(
            scaled_human_data,
            robot_body_pos,
            robot_body_rot,
            body_mapping
        )
        
        # Accumulate errors
        for body, error in pos_errors.items():
            all_position_errors[body].append(error)
        for body, error in ori_errors.items():
            all_orientation_errors[body].append(error)
    
    # Compute statistics
    results = {
        "bvh_file": bvh_file,
        "robot": robot,
        "num_frames": len(human_data_frames),
        "body_mapping": body_mapping,
        "per_body_stats": {},
        "overall_stats": {}
    }
    
    # Per-body statistics
    for body in body_mapping.keys():
        if all_position_errors[body]:
            pos_errors_array = np.array(all_position_errors[body])
            ori_errors_array = np.array(all_orientation_errors[body])
            
            results["per_body_stats"][body] = {
                "position_error_mean": float(np.mean(pos_errors_array)),
                "position_error_std": float(np.std(pos_errors_array)),
                "position_error_max": float(np.max(pos_errors_array)),
                "orientation_error_mean_deg": float(np.rad2deg(np.mean(ori_errors_array))),
                "orientation_error_std_deg": float(np.rad2deg(np.std(ori_errors_array))),
                "orientation_error_max_deg": float(np.rad2deg(np.max(ori_errors_array))),
            }
    
    # Overall statistics (averaged across all bodies and frames)
    all_pos_errors = []
    all_ori_errors = []
    for body in body_mapping.keys():
        if all_position_errors[body]:
            all_pos_errors.extend(all_position_errors[body])
            all_ori_errors.extend(all_orientation_errors[body])
    
    if all_pos_errors:
        all_pos_errors = np.array(all_pos_errors)
        all_ori_errors = np.array(all_ori_errors)
        
        results["overall_stats"] = {
            "mean_position_error": float(np.mean(all_pos_errors)),
            "std_position_error": float(np.std(all_pos_errors)),
            "max_position_error": float(np.max(all_pos_errors)),
            "mean_orientation_error_deg": float(np.rad2deg(np.mean(all_ori_errors))),
            "std_orientation_error_deg": float(np.rad2deg(np.std(all_ori_errors))),
            "max_orientation_error_deg": float(np.rad2deg(np.max(all_ori_errors))),
        }
    
    return results


def print_evaluation_results(results: Dict):
    """
    Pretty print evaluation results.
    
    Args:
        results: Dictionary with evaluation results
    """
    console = Console()
    
    console.print(f"\n[bold cyan]Evaluation Results for {os.path.basename(results['bvh_file'])}[/bold cyan]")
    console.print(f"Robot: {results['robot']}")
    console.print(f"Number of frames: {results['num_frames']}\n")
    
    # Overall statistics
    if results["overall_stats"]:
        console.print("[bold green]Overall Statistics:[/bold green]")
        stats = results["overall_stats"]
        console.print(f"  Mean Position Error: {stats['mean_position_error']:.4f} m (± {stats['std_position_error']:.4f})")
        console.print(f"  Max Position Error: {stats['max_position_error']:.4f} m")
        console.print(f"  Mean Orientation Error: {stats['mean_orientation_error_deg']:.2f}° (± {stats['std_orientation_error_deg']:.2f})")
        console.print(f"  Max Orientation Error: {stats['max_orientation_error_deg']:.2f}°\n")
    
    # Per-body statistics table
    if results["per_body_stats"]:
        table = Table(title="Per-Body Error Statistics")
        table.add_column("Robot Body", style="cyan")
        table.add_column("Human Body", style="magenta")
        table.add_column("Pos Error (m)", justify="right", style="green")
        table.add_column("Ori Error (°)", justify="right", style="yellow")
        
        for body, stats in sorted(results["per_body_stats"].items()):
            human_body = results["body_mapping"][body]
            table.add_row(
                body,
                human_body,
                f"{stats['position_error_mean']:.4f} ± {stats['position_error_std']:.4f}",
                f"{stats['orientation_error_mean_deg']:.2f} ± {stats['orientation_error_std_deg']:.2f}"
            )
        
        console.print(table)


def evaluate_dataset(
    bvh_folder: str,
    robot: str,
    format: str = "lafan1",
    max_files: int = None
) -> List[Dict]:
    """
    Evaluate retargeting quality for entire dataset.
    
    Args:
        bvh_folder: Path to folder containing BVH files
        robot: Robot name
        format: BVH format
        max_files: Maximum number of files to process (None for all)
    
    Returns:
        List of evaluation results for each file
    """
    all_results = []
    
    # Find all BVH files
    bvh_files = []
    for root, _, files in os.walk(bvh_folder):
        for file in files:
            if file.endswith(".bvh"):
                bvh_files.append(os.path.join(root, file))
    
    bvh_files = sorted(bvh_files)
    if max_files:
        bvh_files = bvh_files[:max_files]
    
    print(f"[bold]Found {len(bvh_files)} BVH files to evaluate[/bold]")
    
    # Evaluate each file
    for bvh_file in bvh_files:
        try:
            results = evaluate_motion_sequence(bvh_file, robot, format, verbose=True)
            all_results.append(results)
        except Exception as e:
            print(f"[red]Error processing {bvh_file}: {e}[/red]")
            continue
    
    return all_results


def compute_dataset_statistics(all_results: List[Dict]) -> Dict:
    """
    Compute aggregate statistics across entire dataset.
    
    Args:
        all_results: List of evaluation results
    
    Returns:
        Dictionary with dataset-level statistics
    """
    all_mpe = []
    all_moe = []
    
    for result in all_results:
        if result["overall_stats"]:
            all_mpe.append(result["overall_stats"]["mean_position_error"])
            all_moe.append(result["overall_stats"]["mean_orientation_error_deg"])
    
    dataset_stats = {
        "num_sequences": len(all_results),
        "total_frames": sum(r["num_frames"] for r in all_results),
        "mean_position_error": float(np.mean(all_mpe)) if all_mpe else None,
        "std_position_error": float(np.std(all_mpe)) if all_mpe else None,
        "mean_orientation_error_deg": float(np.mean(all_moe)) if all_moe else None,
        "std_orientation_error_deg": float(np.std(all_moe)) if all_moe else None,
    }
    
    return dataset_stats


def main():
    parser = argparse.ArgumentParser(description="Evaluate motion retargeting quality")
    
    # Input options
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--bvh_file", type=str, help="Single BVH file to evaluate")
    group.add_argument("--bvh_folder", type=str, help="Folder containing BVH files")
    
    # Robot and format
    parser.add_argument(
        "--robot",
        choices=["unitree_g1", "unitree_g1_with_hands", "booster_t1", "stanford_toddy", 
                 "fourier_n1", "engineai_pm01", "pal_talos"],
        default="unitree_g1",
        help="Target robot"
    )
    parser.add_argument(
        "--format",
        choices=["lafan1", "nokov"],
        default="lafan1",
        help="BVH format"
    )
    
    # Output options
    parser.add_argument(
        "--save_results",
        type=str,
        help="Path to save evaluation results (JSON)"
    )
    parser.add_argument(
        "--max_files",
        type=int,
        default=None,
        help="Maximum number of files to process (for testing)"
    )
    
    args = parser.parse_args()
    
    # Evaluate
    if args.bvh_file:
        # Single file evaluation
        results = evaluate_motion_sequence(args.bvh_file, args.robot, args.format, verbose=True)
        print_evaluation_results(results)
        
        if args.save_results:
            os.makedirs(os.path.dirname(args.save_results), exist_ok=True)
            with open(args.save_results, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"\n[green]Results saved to {args.save_results}[/green]")
    
    else:
        # Dataset evaluation
        all_results = evaluate_dataset(args.bvh_folder, args.robot, args.format, args.max_files)
        
        # Compute dataset statistics
        dataset_stats = compute_dataset_statistics(all_results)
        
        # Print summary
        console = Console()
        console.print("\n[bold cyan]Dataset Evaluation Summary[/bold cyan]")
        console.print(f"Number of sequences: {dataset_stats['num_sequences']}")
        console.print(f"Total frames: {dataset_stats['total_frames']}")
        console.print(f"Mean Position Error: {dataset_stats['mean_position_error']:.4f} m (± {dataset_stats['std_position_error']:.4f})")
        console.print(f"Mean Orientation Error: {dataset_stats['mean_orientation_error_deg']:.2f}° (± {dataset_stats['std_orientation_error_deg']:.2f})")
        
        # Save results
        if args.save_results:
            output = {
                "dataset_statistics": dataset_stats,
                "per_sequence_results": all_results
            }
            os.makedirs(os.path.dirname(args.save_results), exist_ok=True)
            with open(args.save_results, 'w') as f:
                json.dump(output, f, indent=2)
            print(f"\n[green]Results saved to {args.save_results}[/green]")


if __name__ == "__main__":
    main()

