# Motion Retargeting Evaluation Pipeline

This document describes the evaluation pipeline for assessing the quality of motion retargeting from LAFAN1 (or other BVH datasets) to humanoid robots.

## Overview

The evaluation pipeline computes two key metrics:

1. **Mean Position Error (MPE)**: Average Euclidean distance between target human body positions and achieved robot body positions (in meters)
2. **Mean Orientation Error (MOE)**: Average angular distance between target human body orientations and achieved robot body orientations (in degrees)

## Installation

The evaluation scripts require matplotlib for visualization:

```bash
pip install matplotlib
```

All other dependencies are already included in the GMR installation.

## Quick Start

### Evaluate a Single Motion

```bash
mjpython scripts/evaluate_retargeting.py \
    --bvh_file /path/to/lafan1/dance2_subject5.bvh \
    --robot unitree_g1 \
    --save_results results/dance2_subject5_eval.json
```

### Evaluate Entire LAFAN1 Dataset

```bash
mjpython scripts/evaluate_retargeting.py \
    --bvh_folder /path/to/lafan1/ \
    --robot unitree_g1 \
    --save_results results/lafan1_unitree_g1_eval.json
```

### Visualize Results

```bash
python scripts/visualize_evaluation_results.py \
    --results_file results/lafan1_unitree_g1_eval.json \
    --output_dir plots/lafan1_unitree_g1
```

## Evaluation Methodology

### 1. Data Flow

```
BVH File → Human Motion Data → Retargeting (IK) → Robot Configuration → Forward Kinematics → Robot Body Poses
                ↓                                                                              ↓
        Scaled Human Targets ←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←
                                                    ↓
                                            Error Computation
```

### 2. Error Metrics

#### Position Error
For each tracked body part:
```
position_error = ||robot_body_position - human_body_position||₂
```

#### Orientation Error
For each tracked body part:
```
orientation_error = arccos(2 * <q_robot, q_human>² - 1)
```
where `q_robot` and `q_human` are quaternions representing orientations.

### 3. Body Mapping

The evaluation uses the same body mapping defined in the IK configuration files (e.g., `ik_configs/bvh_lafan1_to_g1.json`). Only bodies that are actively tracked during retargeting are evaluated.

For Unitree G1 with LAFAN1, typical tracked bodies include:
- Pelvis (root)
- Left/Right hip, knee, ankle
- Torso
- Left/Right shoulder, elbow, wrist
- Head

### 4. Statistics Computed

**Per-Body Statistics:**
- Mean, standard deviation, and maximum position error
- Mean, standard deviation, and maximum orientation error

**Overall Statistics:**
- Aggregated across all tracked bodies and all frames
- Dataset-level statistics (when evaluating multiple sequences)

## Output Files

### Evaluation Results (JSON)

Single sequence evaluation:
```json
{
  "bvh_file": "path/to/file.bvh",
  "robot": "unitree_g1",
  "num_frames": 150,
  "body_mapping": {
    "pelvis": "Hips",
    "left_hip_pitch_link": "LeftUpLeg",
    ...
  },
  "per_body_stats": {
    "pelvis": {
      "position_error_mean": 0.0234,
      "position_error_std": 0.0089,
      "position_error_max": 0.0567,
      "orientation_error_mean_deg": 5.23,
      "orientation_error_std_deg": 2.14,
      "orientation_error_max_deg": 12.45
    },
    ...
  },
  "overall_stats": {
    "mean_position_error": 0.0312,
    "std_position_error": 0.0145,
    "max_position_error": 0.0892,
    "mean_orientation_error_deg": 6.78,
    "std_orientation_error_deg": 3.21,
    "max_orientation_error_deg": 18.92
  }
}
```

Dataset evaluation:
```json
{
  "dataset_statistics": {
    "num_sequences": 496,
    "total_frames": 74400,
    "mean_position_error": 0.0345,
    "std_position_error": 0.0123,
    "mean_orientation_error_deg": 7.12,
    "std_orientation_error_deg": 2.89
  },
  "per_sequence_results": [...]
}
```

### Visualization Outputs

The visualization script generates:

1. **error_distributions.png**: Histograms showing distribution of MPE and MOE across sequences
2. **per_body_errors.png**: Bar charts comparing errors for different body parts
3. **sequence_comparison.png**: Comparison of top 20 sequences with highest errors
4. **evaluation_summary.txt**: Text report with detailed statistics

## Command-Line Options

### evaluate_retargeting.py

```
--bvh_file PATH          Single BVH file to evaluate
--bvh_folder PATH        Folder containing BVH files (for batch evaluation)
--robot NAME             Target robot (default: unitree_g1)
--format {lafan1,nokov}  BVH format (default: lafan1)
--save_results PATH      Path to save JSON results
--max_files N            Maximum number of files to process (for testing)
```

### visualize_evaluation_results.py

```
--results_file PATH      Path to evaluation results JSON
--output_dir PATH        Directory to save plots (default: evaluation_plots)
```

## Example Workflow

### 1. Download LAFAN1 Dataset

```bash
# Download from https://github.com/ubisoft/ubisoft-laforge-animation-dataset
wget https://github.com/ubisoft/ubisoft-laforge-animation-dataset/raw/master/lafan1/lafan1.zip
unzip lafan1.zip -d ~/data/lafan1
```

### 2. Run Evaluation

```bash
# Evaluate on Unitree G1
mjpython scripts/evaluate_retargeting.py \
    --bvh_folder ~/data/lafan1 \
    --robot unitree_g1 \
    --save_results results/lafan1_g1.json

# Evaluate on Booster T1
mjpython scripts/evaluate_retargeting.py \
    --bvh_folder ~/data/lafan1 \
    --robot booster_t1 \
    --save_results results/lafan1_t1.json
```

### 3. Generate Visualizations

```bash
python scripts/visualize_evaluation_results.py \
    --results_file results/lafan1_g1.json \
    --output_dir plots/lafan1_g1

python scripts/visualize_evaluation_results.py \
    --results_file results/lafan1_t1.json \
    --output_dir plots/lafan1_t1
```

### 4. Compare Results

```python
import json

# Load results
with open('results/lafan1_g1.json') as f:
    g1_results = json.load(f)
with open('results/lafan1_t1.json') as f:
    t1_results = json.load(f)

# Compare
print(f"G1 MPE: {g1_results['dataset_statistics']['mean_position_error']:.4f}m")
print(f"T1 MPE: {t1_results['dataset_statistics']['mean_position_error']:.4f}m")
```

## Interpreting Results

### What is a "Good" Error?

The acceptable error depends on your application:

- **High-precision tasks** (e.g., manipulation): MPE < 0.02m, MOE < 5°
- **General motion tracking** (e.g., RL training): MPE < 0.05m, MOE < 10°
- **Coarse motion transfer** (e.g., animation): MPE < 0.10m, MOE < 15°

### Common Issues and Solutions

**High Position Errors:**
- Check human height scaling in IK config
- Verify body mapping is correct
- Adjust position weights in IK config

**High Orientation Errors:**
- Check rotation offsets in IK config
- Increase orientation weights for problematic bodies
- Verify quaternion conventions match

**Specific Body Parts with High Errors:**
- Hands/feet often have higher errors due to end-effector constraints
- Consider adjusting IK weights for those bodies
- Check for joint limit violations

## Advanced Usage

### Custom Evaluation Metrics

You can extend the evaluation script to compute additional metrics:

```python
# Add to evaluate_single_frame function
def evaluate_single_frame(...):
    # ... existing code ...
    
    # Add velocity error
    if prev_qpos is not None:
        velocity_error = np.linalg.norm(qpos - prev_qpos) / dt
    
    # Add joint limit violations
    joint_limit_violations = np.sum(
        (dof_pos < dof_lower_limits) | (dof_pos > dof_upper_limits)
    )
    
    return position_errors, orientation_errors, velocity_error, joint_limit_violations
```

### Filtering Sequences

Evaluate only specific motion types:

```bash
# Only evaluate walking motions
mjpython scripts/evaluate_retargeting.py \
    --bvh_folder ~/data/lafan1 \
    --robot unitree_g1 \
    --save_results results/lafan1_g1_walk.json \
    | grep -E "(walk|run)"
```

### Temporal Analysis

Analyze how errors evolve over time:

```python
import pickle
import numpy as np

# Load retargeted motion
with open('motion.pkl', 'rb') as f:
    motion_data = pickle.load(f)

# Compute per-frame errors
# ... (use evaluation functions)

# Plot temporal evolution
import matplotlib.pyplot as plt
plt.plot(frame_errors)
plt.xlabel('Frame')
plt.ylabel('Position Error (m)')
plt.title('Error Over Time')
plt.show()
```

## Troubleshooting

### "RuntimeError: launch_passive requires mjpython on macOS"

Use `mjpython` instead of `python` to run the evaluation script:

```bash
mjpython scripts/evaluate_retargeting.py ...
```

### "KeyError: body_name"

The body mapping in the IK config doesn't match the BVH skeleton. Check:
- BVH format is correct (lafan1 vs nokov)
- IK config file matches the source format

### Memory Issues with Large Datasets

Process in batches:

```bash
# Process first 50 files
mjpython scripts/evaluate_retargeting.py \
    --bvh_folder ~/data/lafan1 \
    --robot unitree_g1 \
    --max_files 50 \
    --save_results results/batch1.json
```
