#!/usr/bin/env python3
"""
Enhanced BCG Candidate Classifier - Full Run Demo

"""

import os
# Fix threading issues for HPC systems - set before any numpy/sklearn imports
os.environ['NUMEXPR_MAX_THREADS'] = '128'
os.environ['OMP_NUM_THREADS'] = '1'  # Prevent numpy threading conflicts
os.environ['MKL_NUM_THREADS'] = '1'  # Intel MKL threading limit

import json
import subprocess
import sys
from datetime import datetime


# ============================================================================
# CENTRALIZED PATH CONFIGURATION
# ============================================================================

class BCGPathConfig:
    """Centralized configuration for all BCG dataset paths."""
    
    def __init__(self):
        # Base data directory - can be overridden by environment variable
        self.base_data_dir = os.environ.get(
            'BCG_DATA_DIR', 
            '/lcrc/project/cosmo_ai/nramachandra/Projects/BCGs_swing/data/lbleem/bcgs'
        )
    
    def get_paths(self, dataset_type):
        """Get all paths for a given dataset type."""
        if dataset_type == "2p2arcmin":
            return {
                'image_dir': f"{self.base_data_dir}/2p2arcmin/",
                'bcg_csv_clean': f"{self.base_data_dir}/bcgs_2p2arcmin_clean_matched.csv",
                'bcg_csv_coords': f"{self.base_data_dir}/bcgs_2p2arcmin_with_coordinates.csv",
                'desprior_csv_clean': f"{self.base_data_dir}/desprior_candidates_2p2arcmin_clean_matched.csv",
                'desprior_csv_coords': f"{self.base_data_dir}/desprior_candidates_2p2arcmin_with_coordinates.csv",
                'desprior_csv_purged': f"{self.base_data_dir}/desprior_candidates_2p2arcmin_purge_matched.csv"
            }
        elif dataset_type == "3p8arcmin":
            return {
                'image_dir': f"{self.base_data_dir}/3p8arcmin/",
                'bcg_csv_clean': f"{self.base_data_dir}/bcgs_3p8arcmin_clean_matched.csv",
                'bcg_csv_coords': f"{self.base_data_dir}/bcgs_3p8arcmin_with_coordinates.csv",
                'desprior_csv_clean': f"{self.base_data_dir}/desprior_candidates_3p8arcmin_clean_matched.csv",
                'desprior_csv_coords': f"{self.base_data_dir}/desprior_candidates_3p8arcmin_with_coordinates.csv",
                'desprior_csv_purged': f"{self.base_data_dir}/desprior_candidates_3p8arcmin_purge_matched.csv"
            }
        else:
            raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    def get_preferred_bcg_csv(self, dataset_type):
        """Get preferred BCG CSV path (clean version if available, otherwise with_coordinates)."""
        paths = self.get_paths(dataset_type)
        if os.path.exists(paths['bcg_csv_clean']):
            return paths['bcg_csv_clean']
        else:
            return paths['bcg_csv_coords']
    
    def get_preferred_desprior_csv(self, dataset_type):
        """Get preferred DESprior CSV path (clean version if available, otherwise with_coordinates)."""
        paths = self.get_paths(dataset_type)
        # if os.path.exists(paths['desprior_csv_clean']): # pre-purge
        #     return paths['desprior_csv_clean']
        if os.path.exists(paths['desprior_csv_purged']): #post-purge
            return paths['desprior_csv_purged']
        else:
            return paths['desprior_csv_coords']

# Global path configuration instance
_path_config = BCGPathConfig()

def get_bcg_data_ranges(bcg_arcmin_type):
    """Get the actual min/max ranges from BCG data files."""
    try:
        import pandas as pd
        
        # Use centralized path configuration
        csv_path = _path_config.get_preferred_bcg_csv(bcg_arcmin_type)
            
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            z_min, z_max = df['Cluster z'].min(), df['Cluster z'].max()
            delta_min, delta_max = df['delta_mstar_z'].min(), df['delta_mstar_z'].max()
            return f"{z_min:.2f},{z_max:.2f}", f"{delta_min:.2f},{delta_max:.2f}"
    except:
        pass
    
    # Default fallback ranges
    return "0.1,1.2", "-4.0,2.0"


def run_command(command, description):
    """Run a subprocess command and handle errors."""
    print(f"\n{'='*60}")
    print(f"RUNNING: {description}")
    print(f"COMMAND: {command}")
    print('='*60)
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        return True
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Command failed with return code {e.returncode}")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        return False


def main():
    """Main function demonstrating the enhanced BCG workflow."""
    print("="*80)
    print("ENHANCED BCG CANDIDATE CLASSIFIER - FULL WORKFLOW")
    print("="*80)
    print("This script extends the working implementation with:")
    print("1. Uncertainty quantification with probability thresholds")
    print("="*80)
    
    # Dataset selection
    print("\nDataset options:")
    print("1. BCG 3.8 arcmin (default)")
    print("2. BCG 2.2 arcmin")
    
    dataset_choice = input("\nSelect dataset (1-2): ").strip()
    
    # Initialize BCG-specific variables
    use_bcg_data = True
    bcg_arcmin_type = None
    z_range = None
    delta_mstar_z_range = None
    use_additional_features = False
    use_p_rm = False
    use_desprior_candidates = False
    candidate_delta_mstar_range = None
    
    if dataset_choice == "2":
        DATASET_TYPE = "bcg_2p2arcmin" 
        bcg_arcmin_type = "2p2arcmin"
        print(f"\nSelected: BCG 2.2 arcmin dataset")
    else:
        DATASET_TYPE = "bcg_3p8arcmin"
        bcg_arcmin_type = "3p8arcmin"
        print(f"\nSelected: BCG 3.8 arcmin dataset")
    
    # Get paths from centralized configuration
    paths = _path_config.get_paths(bcg_arcmin_type)
    IMAGE_DIR = paths['image_dir']
    TRUTH_TABLE = _path_config.get_preferred_bcg_csv(bcg_arcmin_type)
    
    # Check if real data exists
    if not os.path.exists(IMAGE_DIR) or not os.path.exists(TRUTH_TABLE):
        print("\nWarning: Default data paths do not exist.")
        print(f"Please update IMAGE_DIR and TRUTH_TABLE paths")
        print("\nExpected paths:")
        print(f"  IMAGE_DIR: {IMAGE_DIR}")
        print(f"  TRUTH_TABLE: {TRUTH_TABLE}")
        
        use_real_data = input("\nContinue with these paths anyway? (y/N): ").strip().lower()
        if use_real_data not in ['y', 'yes']:
            print("Please update the data paths and run again.")
            return
    
    # BCG dataset specific options
    print("\n" + "="*60)
    print("BCG DATASET CONFIGURATION")
    print("="*60)
    print("Configure options specific to the new BCG dataset.")
    
    # Additional features option
    use_additional_features_input = input("\nInclude redshift and delta_mstar_z as additional features? (Y/n): ").strip().lower()
    if use_additional_features_input == "":
        use_additional_features_input = "y"  # Default to Y
    use_additional_features = use_additional_features_input not in ['n', 'no']
    
    # p_RM (RedMapper centrality) probabilities option
    print("\np_RM (RedMapper centrality probabilities):")
    print("These can be used for training supervision (loss weighting, evaluation) but")
    print("will NOT be used as input features during testing.")
    use_p_rm_input = input("Use p_RM for training supervision? (Y/n): ").strip().lower()
    if use_p_rm_input == "":
        use_p_rm_input = "y"  # Default to Y
    use_p_rm = use_p_rm_input not in ['n', 'no']
    
    # Filtering options
    print("\nFiltering options:")
    apply_filters = input("Apply redshift or delta_mstar_z filters? (Y/n): ").strip().lower()
    if apply_filters == "":
        apply_filters = "y"  # Default to Y
    
    if apply_filters in ['y', 'yes']:
        # Get actual data ranges
        z_data_range, delta_data_range = get_bcg_data_ranges(bcg_arcmin_type)
        
        # Redshift filtering
        z_input = input(f"Redshift range (format: min,max, data range: {z_data_range}, or press Enter for default 0.2,1): ").strip()
        if z_input == "":
            z_input = "0.2,1"  # Default redshift range
        if z_input:
            try:
                z_min, z_max = map(lambda x: float(x.strip()), z_input.split(','))
                z_range = f"{z_min},{z_max}"
                print(f"Applied redshift filter: [{z_min}, {z_max}]")
            except:
                print("Invalid format, skipping redshift filter")
        
        # Delta M* z filtering
        delta_input = input(f"Delta M* z range (format: min,max, data range: {delta_data_range}, or press Enter for default -3.5,0): ").strip()
        if delta_input == "":
            delta_input = "-3.5,0"  # Default delta_mstar range
        if delta_input:
            try:
                delta_min, delta_max = map(lambda x: float(x.strip()), delta_input.split(','))
                delta_mstar_z_range = f"{delta_min},{delta_max}"
                print(f"Applied delta M* z filter: [{delta_min}, {delta_max}]")
            except:
                print("Invalid format, skipping delta M* z filter")
    
    # DESprior candidates option
    print("\nCandidate selection:")
    use_desprior_input = input("Use DESprior candidates instead of automatic detection? (Y/n): ").strip().lower()
    if use_desprior_input == "":
        use_desprior_input = "y"  # Default to Y
    use_desprior_candidates = use_desprior_input not in ['n', 'no']
    
    if use_desprior_candidates:
        # DESprior candidate filtering
        candidate_delta_input = input("Filter DESprior candidates by delta_mstar range (format: min,max, or press Enter for default -3.5,0): ").strip()
        if candidate_delta_input == "":
            candidate_delta_input = "-3.5,0"  # Default candidate delta_mstar range
        if candidate_delta_input:
            try:
                candidate_delta_min, candidate_delta_max = map(lambda x: float(x.strip()), candidate_delta_input.split(','))
                candidate_delta_mstar_range = f"{candidate_delta_min},{candidate_delta_max}"
                print(f"Applied candidate delta_mstar filter: [{candidate_delta_min}, {candidate_delta_max}]")
            except:
                print("Invalid format, skipping candidate delta_mstar filter")
        
        print("\nUsing DESprior catalog candidates")
    else:
        print("Using automatic candidate detection")
    
    print(f"\nBCG Configuration Summary:")
    print(f"  Dataset: {bcg_arcmin_type}")
    print(f"  Additional features: {use_additional_features}")
    print(f"  p_RM weighting: {use_p_rm}")
    print(f"  Redshift filter: {z_range if z_range else 'None'}")
    print(f"  Delta M* z filter: {delta_mstar_z_range if delta_mstar_z_range else 'None'}")
    print(f"  DESprior candidates: {use_desprior_candidates}")
    if candidate_delta_mstar_range:
        print(f"  Candidate delta_mstar filter: {candidate_delta_mstar_range}")
    
    # ENHANCEMENT 1: Color Features option  
    print("\n" + "="*60)
    print("ENHANCEMENT 1: COLOR FEATURES")
    print("="*60)
    print("Color features help distinguish red-sequence BCG candidates from")
    print("bright white objects (stars, QSOs) that often cause false positives.")
    print("This preserves RGB color information lost during grayscale conversion.")
    
    use_color_features = input("\nEnable color features for red-sequence detection? (Y/n): ").strip().lower()
    if use_color_features == "":
        use_color_features = "y"  # Default to Y
    use_color_features = use_color_features not in ['n', 'no']
    
    if use_color_features:
        print("Color features will be extracted from RGB patches to identify red objects.")
        print("This includes color ratios, spatial color variation, and PCA-reduced color info.")
    else:
        print("Using traditional grayscale-based features only.")
    
    # ENHANCEMENT 2: Uncertainty Quantification option
    print("\n" + "="*60)
    print("ENHANCEMENT 2: UNCERTAINTY QUANTIFICATION")
    print("="*60)
    print("Uncertainty quantification provides calibrated probabilities for each")
    print("candidate being a BCG. Over a threshold = 'detection'.")
    print("This addresses the need for probabilistic outputs and confidence estimates.")
    
    use_uq = input("\nEnable uncertainty quantification? (Y/n): ").strip().lower()
    if use_uq == "":
        use_uq = "y"  # Default to Y
    use_uq = use_uq not in ['n', 'no']
    
    # UQ parameters
    detection_threshold = 0.5
    if use_uq:
        print("\nUncertainty quantification parameters:")
        print(f"Detection threshold: {detection_threshold} (candidates above this probability are considered 'detections')")
        modify_uq = input("Modify detection threshold? (y/N): ").strip().lower()
        
        if modify_uq in ['y', 'yes']:
            detection_threshold = float(input("Detection threshold (0.0-1.0, default 0.5): ") or "0.5")
            detection_threshold = max(0.0, min(1.0, detection_threshold))
            print(f"Using detection threshold: {detection_threshold}")
        
        print("Above threshold = BCG detection, below = insufficient confidence")
    else:
        print("Using traditional deterministic classification")
    
    # ENHANCEMENT 3: Feature Importance Analysis option
    print("\n" + "="*60)
    print("ENHANCEMENT 3: FEATURE IMPORTANCE ANALYSIS")
    print("="*60)
    print("Feature importance analysis provides insights into which features are")
    print("most important for BCG classification. This includes:")
    print("- SHAP (SHapley Additive exPlanations) for rigorous feature attribution")
    print("- Permutation importance for performance-based importance")
    print("- Individual sample explanations for understanding specific predictions")
    print("- Comprehensive visualizations and reports")
    
    run_analysis = input("\nRun feature importance analysis after training/testing? (Y/n): ").strip().lower()
    if run_analysis == "":
        run_analysis = "y"  # Default to Y
    run_analysis = run_analysis not in ['n', 'no']
    
    # Analysis parameters
    analysis_methods = ['shap', 'gradient']
    analysis_samples = 500
    
    if run_analysis:
        print("\nFeature importance analysis configuration:")
        print(f"Default methods: {', '.join(analysis_methods)}")
        print(f"Default analysis samples: {analysis_samples}")
        
        modify_analysis = input("Modify analysis parameters? (y/N): ").strip().lower()
        if modify_analysis == "":
            modify_analysis = "n"  # Default to N
        
        if modify_analysis in ['y', 'yes']:
            print("\nAvailable analysis methods:")
            print("1. shap - SHapley Additive exPlanations (comprehensive, slower)")
            print("2. gradient - Gradient-based importance (fast, neural network specific)")
            
            methods_input = input("Select methods (comma-separated, e.g., 'shap,gradient'): ").strip()
            if methods_input:
                analysis_methods = [m.strip() for m in methods_input.split(',')]
            
            analysis_samples_input = input(f"Number of samples for analysis (default {analysis_samples}): ").strip()
            if analysis_samples_input:
                analysis_samples = int(analysis_samples_input)
        
        print(f"Analysis will use methods: {', '.join(analysis_methods)}")
        print(f"Analysis will process: {analysis_samples} samples")

        # Check if SHAP is requested
        if 'shap' in analysis_methods:
            print("\nNote: SHAP analysis requires the 'shap' package.")
            print("Install with: pip install shap")
    else:
        print("Skipping feature importance analysis")

    # ENHANCEMENT 4: CCG Probability Analysis option
    print("\n" + "="*60)
    print("ENHANCEMENT 4: CCG PROBABILITY ANALYSIS (p_{CCG})")
    print("="*60)
    print("CCG probability analysis provides an independent verification of BCG")
    print("identification using cluster member density. True central galaxies should")
    print("be located near the center of the cluster member distribution.")
    print("\nThis is a POST-PROCESSING step that runs AFTER testing.")
    print("\nNew ADAPTIVE method: p_CCG is based on member fractions (n_i / N_total)")
    print("normalized by each cluster's total member count.")

    run_ccg_analysis = input("\nRun p_{CCG} cluster member analysis after testing? (Y/n): ").strip().lower()
    if run_ccg_analysis == "":
        run_ccg_analysis = "y"  # Default to Y
    run_ccg_analysis = run_ccg_analysis not in ['n', 'no']

    # CCG analysis parameters - new adaptive method defaults
    ccg_radius_kpc = 300.0
    ccg_pmem_cutoff = 0.2
    ccg_n_images = 20
    ccg_use_adaptive = True
    ccg_dominance_fraction = 0.4
    ccg_min_member_fraction = 0.05
    ccg_distribution_mode = 'proportional'
    ccg_relative_threshold = 5.0  # Legacy method parameter

    if run_ccg_analysis:
        print("\nCCG analysis parameters (ADAPTIVE method):")
        print(f"  Search radius: {ccg_radius_kpc} kpc (200-400 kpc typical)")
        print(f"  p_mem cutoff: {ccg_pmem_cutoff} (minimum membership probability)")
        print(f"  Dominance fraction: {ccg_dominance_fraction} ({ccg_dominance_fraction*100:.0f}% of cluster members)")
        print(f"  Min member fraction: {ccg_min_member_fraction} ({ccg_min_member_fraction*100:.0f}% threshold)")
        print(f"  Distribution mode: {ccg_distribution_mode}")
        print(f"  Number of images: {ccg_n_images}")

        modify_ccg_params = input("Modify CCG analysis parameters? (y/N): ").strip().lower()
        if modify_ccg_params in ['y', 'yes']:
            ccg_radius_input = input(f"Search radius in kpc (default {ccg_radius_kpc}): ").strip()
            if ccg_radius_input:
                ccg_radius_kpc = float(ccg_radius_input)

            ccg_pmem_input = input(f"p_mem cutoff (default {ccg_pmem_cutoff}): ").strip()
            if ccg_pmem_input:
                ccg_pmem_cutoff = float(ccg_pmem_input)

            ccg_dom_input = input(f"Dominance fraction (default {ccg_dominance_fraction}, e.g. 0.4 = 40%): ").strip()
            if ccg_dom_input:
                ccg_dominance_fraction = float(ccg_dom_input)

            ccg_min_input = input(f"Min member fraction (default {ccg_min_member_fraction}, e.g. 0.05 = 5%): ").strip()
            if ccg_min_input:
                ccg_min_member_fraction = float(ccg_min_input)

            ccg_dist_input = input(f"Distribution mode [proportional/equal] (default {ccg_distribution_mode}): ").strip().lower()
            if ccg_dist_input in ['proportional', 'equal']:
                ccg_distribution_mode = ccg_dist_input

            ccg_images_input = input(f"Number of physical images to generate (default {ccg_n_images}): ").strip()
            if ccg_images_input:
                ccg_n_images = int(ccg_images_input)

        print(f"\nCCG Analysis Configuration (ADAPTIVE):")
        print(f"  Search radius: {ccg_radius_kpc} kpc")
        print(f"  p_mem cutoff: {ccg_pmem_cutoff}")
        print(f"  Dominance fraction: {ccg_dominance_fraction} ({ccg_dominance_fraction*100:.0f}%)")
        print(f"  Min member fraction: {ccg_min_member_fraction} ({ccg_min_member_fraction*100:.0f}%)")
        print(f"  Distribution mode: {ccg_distribution_mode}")
        print(f"  Images to generate: {ccg_n_images}")
    else:
        print("Skipping CCG probability analysis")

    # Traditional candidate detection parameters (only for automatic candidate detection)
    if not use_desprior_candidates:
        print("\n" + "="*60)
        print("TRADITIONAL CANDIDATE DETECTION PARAMETERS")
        print("="*60)
        print("These control the base candidate finding algorithm")
        
        modify_params = input("Modify candidate detection parameters? (y/N): ").strip().lower()
        
        if modify_params in ['y', 'yes']:
            print("\nCandidate detection parameters:")
            min_distance = int(input("Minimum distance between candidates (default 8): ") or "8")
            threshold_rel = float(input("Relative brightness threshold (default 0.1): ") or "0.1")
            exclude_border = int(input("Exclude border pixels (default 0): ") or "0")
            max_candidates = int(input("Maximum candidates per image (default 50): ") or "50")
        else:
            min_distance = 8
            threshold_rel = 0.1
            exclude_border = 0
            max_candidates = 50
            print(f"Using improved defaults: min_distance={min_distance}, threshold_rel={threshold_rel}")
    else:
        # Use default values for DESprior (these parameters won't be used in DESprior mode)
        min_distance = 8
        threshold_rel = 0.1
        exclude_border = 0
        max_candidates = 50
        print("\n" + "="*60)
        print("CANDIDATE DETECTION PARAMETERS")
        print("="*60)
        print("Using DESprior catalog candidates - automatic detection parameters not needed")
    
    # Training parameters
    print("\n" + "="*60)
    print("TRAINING PARAMETERS")
    print("="*60)
    modify_training = input("Modify training parameters? (y/N): ").strip().lower()
    
    if modify_training in ['y', 'yes']:
        epochs = int(input("Number of epochs (default 256): ") or "256")
        batch_size = int(input("Batch size (default 32): ") or "32")
        lr = float(input("Learning rate (default 0.00005): ") or "0.00005")
    else:
        epochs = 256
        batch_size = 32
        lr = 0.00005
        print(f"Using defaults: epochs={epochs}, batch_size={batch_size}, lr={lr}")
    
    # Feature extraction parameters
    print("\n" + "="*60)
    print("FEATURE EXTRACTION PARAMETERS")
    print("="*60)
    print("Patch size determines the spatial resolution for feature extraction.")
    print("Larger patches capture more context but increase computational cost.")
    modify_features = input("Modify feature extraction parameters? (y/N): ").strip().lower()
    
    if modify_features in ['y', 'yes']:
        print("\nAvailable patch sizes:")
        print("  64x64 pixels (default) - Good balance of context and efficiency")
        print("  128x128 pixels - More spatial context, higher computation")
        print("  256x256 pixels - Maximum context, highest computation")
        patch_size = int(input("Patch size (64, 128, 256, default 64): ") or "64")
        if patch_size not in [64, 128, 256]:
            print(f"Warning: Unusual patch size {patch_size}. Using anyway.")
    else:
        patch_size = 64
        print(f"Using default patch size: {patch_size}x{patch_size} pixels")
    
    # Choose which implementation to use
    print("\n" + "="*60)
    print("IMPLEMENTATION CHOICE")
    print("="*60)
    
    reasons = []
    if use_color_features:
        reasons.append("Color features")
    if use_uq:
        reasons.append("Uncertainty quantification")
    reasons.append("BCG dataset support")
    
    print(f"Enhanced features requested - using enhanced scripts")
    print(f"Reasons: {', '.join(reasons)}")
    use_enhanced = True
    train_script = "train.py"
    test_script = "test.py"
    
    # Output directory setup
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = "candidate_classifier"
    if use_color_features:
        experiment_name += "_color"
    if use_uq:
        experiment_name += "_uq"
    
    output_dir = f"./trained_models/{experiment_name}_run_{timestamp}"
    print(f"\nExperiment output directory: {output_dir}")

    # Define clean subdirectory structure
    dirs = {
        'models': os.path.join(output_dir, 'models'),
        'config': os.path.join(output_dir, 'config'),
        'plots': os.path.join(output_dir, 'plots'),
        'evaluation': os.path.join(output_dir, 'evaluation'),
        'feature_analysis': os.path.join(output_dir, 'feature_analysis'),
        'literature': os.path.join(output_dir, 'literature'),
        'ccg_analysis': os.path.join(output_dir, 'ccg_analysis'),
    }
    
    # Build training command
    train_command = f"""python {train_script} \\
        --image_dir "{IMAGE_DIR}" \\
        --truth_table "{TRUTH_TABLE}" \\
        --dataset_type {DATASET_TYPE} \\
        --epochs {epochs} \\
        --batch_size {batch_size} \\
        --lr {lr} \\
        --min_distance {min_distance} \\
        --threshold_rel {threshold_rel} \\
        --exclude_border {exclude_border} \\
        --max_candidates {max_candidates} \\
        --patch_size {patch_size} \\
        --output_dir "{output_dir}" \\
        --plot"""
    
    # Add enhanced feature flags if using enhanced scripts
    if use_enhanced:
        if use_color_features:
            train_command += " --use_color_features"
        
        if use_uq:
            train_command += f" --use_uq --detection_threshold {detection_threshold}"
    
    # Add BCG dataset flags
    train_command += f" --use_bcg_data --bcg_arcmin_type {bcg_arcmin_type}"
    
    # Add BCG CSV path
    train_command += f" --bcg_csv_path='{TRUTH_TABLE}'"
    
    if use_additional_features:
        train_command += " --use_additional_features"
        
    if use_p_rm:
        train_command += " --use_p_rm"
    
    if z_range:
        train_command += f" --z_range='{z_range}'"
    
    if delta_mstar_z_range:
        train_command += f" --delta_mstar_z_range='{delta_mstar_z_range}'"
    
    if use_desprior_candidates:
        train_command += " --use_desprior_candidates"
        
        if candidate_delta_mstar_range:
            train_command += f" --candidate_delta_mstar_range='{candidate_delta_mstar_range}'"
        
        # Add DESprior candidate CSV path
        desprior_csv = _path_config.get_preferred_desprior_csv(bcg_arcmin_type)
        train_command += f" --desprior_csv_path='{desprior_csv}'"
    
    # Check for GPU
    gpu_available = input("\nUse GPU if available? (Y/n): ").strip().lower()
    if gpu_available not in ['n', 'no']:
        train_command += " --use_gpu"
    
    # Create output directory structure
    os.makedirs(output_dir, exist_ok=True)
    for subdir in dirs.values():
        os.makedirs(subdir, exist_ok=True)

    # Save CCG analysis config to JSON for training_curves.png text box
    ccg_config = {
        'ccg_radius_kpc': ccg_radius_kpc,
        'ccg_pmem_cutoff': ccg_pmem_cutoff,
        'ccg_dominance_fraction': ccg_dominance_fraction,
        'ccg_min_member_fraction': ccg_min_member_fraction,
        'ccg_distribution_mode': ccg_distribution_mode,
        'ccg_n_images': ccg_n_images,
        'detection_threshold': detection_threshold if use_uq else 0.5
    }
    ccg_config_path = os.path.join(dirs['config'], 'ccg_config.json')
    with open(ccg_config_path, 'w') as f:
        json.dump(ccg_config, f, indent=2)
    print(f"CCG config saved to: {ccg_config_path}")

    # Step 1: Training
    print("\n" + "="*80)
    print("STEP 1: TRAINING BCG CLASSIFIER")
    print("="*80)

    feature_summary = []
    if use_color_features:
        feature_summary.append("Color features (red-sequence detection)")
    if use_uq:
        feature_summary.append("Uncertainty quantification")
    
    if feature_summary:
        print("Enhanced features enabled:")
        for feature in feature_summary:
            print(f"  ✓ {feature}")
        print()
    else:
        print("Using traditional approach (proven working implementation)")
        print()
    
    if not run_command(train_command, f"Training BCG classifier with {train_script}"):
        print("Training failed. Stopping execution.")
        return
    
    # Step 2: Find best model and organize files into subdirectories
    import shutil

    if use_uq:
        model_name = "best_probabilistic_classifier"
    else:
        model_name = "best_candidate_classifier"

    # Move model files from root to models/ subdirectory
    for name in [model_name, model_name.replace("best_", "final_")]:
        for suffix in ['.pth', '_scaler.pkl', '_color_extractor.pkl']:
            src = os.path.join(output_dir, f"{name}{suffix}")
            if os.path.exists(src):
                dst = os.path.join(dirs['models'], f"{name}{suffix}")
                shutil.move(src, dst)
                print(f"  Moved: {os.path.basename(src)} -> models/")

    # Move training outputs to plots/
    for fname in ['training_curves.png', 'training_curves.csv', 'training_data.csv']:
        src = os.path.join(output_dir, fname)
        if os.path.exists(src):
            shutil.move(src, os.path.join(dirs['plots'], fname))

    model_path = os.path.join(dirs['models'], f"{model_name}.pth")
    scaler_path = os.path.join(dirs['models'], f"{model_name}_scaler.pkl")

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print(f"Expected model files not found:")
        print(f"  Model: {model_path}")
        print(f"  Scaler: {scaler_path}")
        print("Checking for final model...")
        final_model_name = model_name.replace("best_", "final_")
        model_path = os.path.join(dirs['models'], f"{final_model_name}.pth")
        scaler_path = os.path.join(dirs['models'], f"{final_model_name}_scaler.pkl")

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        print("No trained models found. Training may have failed.")
        return

    # Step 3: Testing
    print("\n" + "="*80)
    print("STEP 2: TESTING BCG CLASSIFIER")
    print("="*80)

    test_output_dir = dirs['evaluation']
    
    test_command = f"""python {test_script} \\
        --model_path "{model_path}" \\
        --scaler_path "{scaler_path}" \\
        --image_dir "{IMAGE_DIR}" \\
        --truth_table "{TRUTH_TABLE}" \\
        --dataset_type {DATASET_TYPE} \\
        --min_distance {min_distance} \\
        --threshold_rel {threshold_rel} \\
        --exclude_border {exclude_border} \\
        --max_candidates {max_candidates} \\
        --patch_size {patch_size} \\
        --show_samples 500 \\
        --show_failures 100 \\
        --output_dir "{test_output_dir}" \\
        --save_results"""
    
    # Add enhanced feature flags to test command if using enhanced scripts
    if use_enhanced:
        if use_color_features:
            test_command += " --use_color_features"
        
        if use_uq:
            test_command += f" --use_uq --detection_threshold {detection_threshold}"
    
    # Add BCG dataset flags to test command
    test_command += f" --use_bcg_data --bcg_arcmin_type {bcg_arcmin_type}"
    
    # Add BCG CSV path
    test_command += f" --bcg_csv_path='{TRUTH_TABLE}'"
    
    if use_additional_features:
        test_command += " --use_additional_features"
        
    if use_p_rm:
        test_command += " --use_p_rm"
    
    if z_range:
        test_command += f" --z_range='{z_range}'"
    
    if delta_mstar_z_range:
        test_command += f" --delta_mstar_z_range='{delta_mstar_z_range}'"
    
    if use_desprior_candidates:
        test_command += " --use_desprior_candidates"
        
        if candidate_delta_mstar_range:
            test_command += f" --candidate_delta_mstar_range='{candidate_delta_mstar_range}'"
        
        # Add DESprior candidate CSV path
        desprior_csv = _path_config.get_preferred_desprior_csv(bcg_arcmin_type)
        test_command += f" --desprior_csv_path='{desprior_csv}'"
    
    if not run_command(test_command, f"Testing BCG classifier with {test_script}"):
        print("Testing failed.")
        return
    
    # Step 3: Feature Importance Analysis (if requested)
    analysis_output_dir = None
    if run_analysis:
        print("\n" + "="*80)
        print("STEP 3: FEATURE IMPORTANCE ANALYSIS")
        print("="*80)

        analysis_output_dir = dirs['feature_analysis']

        # Prepare test data path for analysis
        test_data_path = os.path.join(test_output_dir, "test_features.npz")
        if not os.path.exists(test_data_path):
            print("Warning: Test features file not found. Checking for evaluation data...")
            # Check for proper feature data
            test_features_npz = os.path.join(test_output_dir, "test_features.npz")
            evaluation_csv = os.path.join(test_output_dir, "evaluation_results.csv")
            
            if os.path.exists(test_features_npz):
                print("Found test features file for analysis...")
                test_data_path = test_features_npz
            elif os.path.exists(evaluation_csv):
                print("WARNING: Only evaluation CSV found, which lacks the original model features.")
                print("Feature importance analysis requires the original high-dimensional feature vectors,")
                print("not the evaluation results. Skipping feature importance analysis.")
                print("")
                print("To enable feature importance analysis in future runs:")
                print("1. Modify test.py to save features during evaluation, or")
                print("2. Re-extract features from the original dataset")
                print("")
                run_analysis = False
                test_data_path = None
            else:
                print("No suitable data found for analysis. Skipping feature importance analysis.")
                run_analysis = False
        
        if run_analysis:
            # Build analysis command
            analysis_command = f"""python -c "
import sys
sys.path.append('.')
from analysis.run_analysis import BCGAnalysisRunner
import os

config = {{
    'model_path': '{model_path}',
    'data_path': '{test_data_path}',
    'model_type': '{'probabilistic' if use_uq else 'deterministic'}',
    'probabilistic_model': {use_uq},
    'output_dir': '{analysis_output_dir}',
    'analysis_methods': {analysis_methods},
    'analysis_samples': {analysis_samples},
    'features': {{
        'use_color': {use_color_features},
        'use_auxiliary': {use_additional_features}
    }}
}}

print('Starting BCG feature importance analysis...')
runner = BCGAnalysisRunner(**config)
try:
    results = runner.run_complete_analysis()
    print(f'Analysis completed successfully!')
    print(f'Results saved to: {analysis_output_dir}')
except Exception as e:
    print(f'Analysis failed: {{e}}')
    import traceback
    traceback.print_exc()
"
"""
            
            if not run_command(analysis_command, "Running comprehensive feature importance analysis"):
                print("Feature importance analysis failed, but continuing with workflow...")
                analysis_output_dir = None
            else:
                print(f"Feature importance analysis completed successfully!")
                print(f"Analysis results saved to: {analysis_output_dir}")
    
    # Step 4: Generate Diagnostic Plots
    step_number = 4 if run_analysis else 3
    print(f"\n" + "="*80)
    print(f"STEP {step_number}: GENERATING DIAGNOSTIC PLOTS")
    print("="*80)

    # Generate diagnostic plots from evaluation results
    evaluation_csv = os.path.join(test_output_dir, "evaluation_results.csv")
    if os.path.exists(evaluation_csv):
        diagnostic_command = f"python -c \"from utils.diagnostic_plots import create_diagnostic_plots; create_diagnostic_plots('{evaluation_csv}', '{output_dir}')\""

        if not run_command(diagnostic_command, "Generating diagnostic plots"):
            print("Diagnostic plotting failed, but continuing...")
        else:
            print(f"Diagnostic plots saved to: {output_dir}/diagnostic_plots.png")

        # Build config dict for hyperparameter display in plots
        plot_config = {
            'epochs': epochs,
            'batch_size': batch_size,
            'lr': lr,
            'dataset': bcg_arcmin_type,
            'additional_features': use_additional_features,
            'p_rm': use_p_rm,
            'z_range': z_range if z_range else 'None',
            'delta_mstar_z_range': delta_mstar_z_range if delta_mstar_z_range else 'None',
            'desprior_candidates': use_desprior_candidates,
        }
        if candidate_delta_mstar_range:
            plot_config['candidate_delta_mstar_range'] = candidate_delta_mstar_range

        # Save config to file for plotting functions to use
        config_file = os.path.join(dirs['config'], 'experiment_config.json')
        with open(config_file, 'w') as f:
            json.dump(plot_config, f, indent=2)
        print(f"Experiment config saved to: {config_file}")

        # Generate sectors plot (donut charts for rank analysis)
        sectors_command = f"python -c \"import json; from plotting.plot_sectors_hardcoded import create_sectors_plot; config = json.load(open('{config_file}')); create_sectors_plot('{evaluation_csv}', '{output_dir}', config=config)\""

        if not run_command(sectors_command, "Generating sectors plot"):
            print("Sectors plotting failed, but continuing...")
        else:
            print(f"Sectors plot saved to: {output_dir}/diagnostic_plots_sectors.png")

        # Generate rank histogram plots (r_center and p_RM histograms by rank)
        rank_histograms_command = f"python -c \"from plotting.plot_rank_histograms import create_rank_histograms; create_rank_histograms('{evaluation_csv}', '{output_dir}', dataset_type='{bcg_arcmin_type}')\""

        if not run_command(rank_histograms_command, "Generating rank histograms"):
            print("Rank histogram plotting failed, but continuing...")
        else:
            print(f"Rank histograms saved to: {output_dir}/rank_histograms.png")

        # Generate completeness and purity plots.
        # Identified CCG = top-ranked candidate if its probability >= detection threshold;
        # completeness = matched / all images, purity = matched / identified images.
        # (Replaces plotting/plot_completeness_purity.py, whose purity mixed definitions.)
        cp_threshold = detection_threshold if use_uq else 0.5
        completeness_command = (
            f"python plotting/plot_completeness_purity_threshold.py \"{evaluation_csv}\" "
            f"\"{TRUTH_TABLE}\" \"{dirs['plots']}\" --detection_threshold {cp_threshold}"
        )

        if not run_command(completeness_command, "Generating completeness and purity plots"):
            print("Completeness/purity plotting failed, but continuing...")
        else:
            print(f"Completeness and purity plots saved to: {dirs['plots']}/completeness_purity_threshold.png")
        # Move generated plots from root to plots/ directory
        plots_to_move = [
            'diagnostic_plots.png', 'diagnostic_plots.pdf',
            'diagnostic_plots_sectors.png', 'diagnostic_plots_sectors.pdf',
            'rank_histograms.png', 'rank_histograms.pdf',
            'completeness_purity_plots.png', 'completeness_purity_plots.pdf'
        ]
        for fname in plots_to_move:
            src = os.path.join(output_dir, fname)
            if os.path.exists(src):
                # Use cleaner names (remove redundant prefixes)
                clean_name = fname.replace('diagnostic_plots_', '').replace('_plots', '')
                dst = os.path.join(dirs['plots'], clean_name)
                shutil.move(src, dst)
        print(f"  Moved diagnostic plots to: {dirs['plots']}/")

    else:
        print(f"Warning: Evaluation results file not found: {evaluation_csv}")
        print("Skipping diagnostic plots generation.")

    # Step 5: Generate Additional Analysis Plots
    step_number = 5 if run_analysis else 4
    print(f"\n" + "="*80)
    print(f"STEP {step_number}: GENERATING ADDITIONAL ANALYSIS PLOTS")
    print("="*80)

    # Run plot_eval_results.py if evaluation_results.csv exists
    evaluation_csv = os.path.join(test_output_dir, "evaluation_results.csv")
    if os.path.exists(evaluation_csv):
        eval_plot_command = f"python plotting/plot_eval_results.py \"{evaluation_csv}\""
        if not run_command(eval_plot_command, "Generating evaluation analysis plots"):
            print("Evaluation plotting failed, but continuing...")
        else:
            print(f"Evaluation analysis plots saved to: {test_output_dir}/")
    else:
        print(f"Warning: evaluation_results.csv not found, skipping plot_eval_results.py")

    # Run plot_physical_results.py if feature importance CSV directory exists
    if run_analysis and analysis_output_dir:
        csv_reports_dir = os.path.join(analysis_output_dir, "csv_reports")
        if os.path.exists(csv_reports_dir):
            physical_plot_command = f"python plotting/plot_physical_results.py \"{csv_reports_dir}\""
            if not run_command(physical_plot_command, "Generating physical feature importance plots"):
                print("Physical feature plotting failed, but continuing...")
            else:
                print(f"Physical feature plots saved to: {csv_reports_dir}/")
        else:
            print(f"Warning: CSV reports directory not found, skipping plot_physical_results.py")
    else:
        print("Skipping plot_physical_results.py (no feature importance analysis)")

    # Step 6: Generate Literature Comparison Analysis
    step_number = 6 if run_analysis else 5
    print(f"\n" + "="*80)
    print(f"STEP {step_number}: GENERATING LITERATURE COMPARISON ANALYSIS")
    print("="*80)

    # Run comprehensive analysis script
    lit_analysis_script = os.path.join("analysis", "literature_comparison", "comprehensive_analysis.py")
    if os.path.exists(lit_analysis_script):
        lit_analysis_command = f"python {lit_analysis_script} \"{output_dir}\""
        if not run_command(lit_analysis_command, "Generating literature comparison analysis and plots"):
            print("Literature comparison analysis failed, but continuing...")
        else:
            # Move literature_analysis to literature/
            old_lit_dir = os.path.join(output_dir, "literature_analysis")
            if os.path.exists(old_lit_dir) and old_lit_dir != dirs['literature']:
                for f in os.listdir(old_lit_dir):
                    shutil.move(os.path.join(old_lit_dir, f), dirs['literature'])
                os.rmdir(old_lit_dir)
            print(f"Literature comparison analysis complete!")
            print(f"  📊 9 publication-quality plots saved to: {dirs['literature']}/")
            print(f"  📚 Comparison with 4 recent papers (2022-2025)")
    else:
        print(f"Warning: Literature comparison script not found: {lit_analysis_script}")
        print("Skipping literature comparison analysis")

    # Step 7 (or 6): CCG Probability Analysis
    ccg_step_number = 7 if run_analysis else 6
    print(f"\n" + "="*80)
    print(f"STEP {ccg_step_number}: CCG PROBABILITY ANALYSIS (p_{{CCG}})")
    print("="*80)

    ccg_output_dir = None
    if run_ccg_analysis:
        print("Computing p_{CCG} based on cluster member density around top candidates...")
        print(f"  Method: ADAPTIVE (per-image member fractions)")
        print(f"  Search radius: {ccg_radius_kpc} kpc")
        print(f"  p_mem cutoff: {ccg_pmem_cutoff}")
        print(f"  Dominance fraction: {ccg_dominance_fraction} ({ccg_dominance_fraction*100:.0f}%)")
        print(f"  Min member fraction: {ccg_min_member_fraction} ({ccg_min_member_fraction*100:.0f}%)")
        print(f"  Distribution mode: {ccg_distribution_mode}")
        print(f"  Images to generate: {ccg_n_images}")

        # Run CCG analysis with adaptive method
        # Use same DESprior candidates as ProbabilisticTesting plots
        desprior_csv = _path_config.get_preferred_desprior_csv(bcg_arcmin_type)
        ccg_output_dir = dirs['ccg_analysis']
        ccg_analysis_command = f"""python run_ccg_analysis.py \\
            --experiment_dir "{output_dir}" \\
            --image_dir "{IMAGE_DIR}" \\
            --dataset_type {bcg_arcmin_type} \\
            --radius_kpc {ccg_radius_kpc} \\
            --pmem_cutoff {ccg_pmem_cutoff} \\
            --use_adaptive true \\
            --dominance_fraction {ccg_dominance_fraction} \\
            --min_member_fraction {ccg_min_member_fraction} \\
            --distribution_mode {ccg_distribution_mode} \\
            --desprior_csv_path "{desprior_csv}" \\
            --output_dir "{ccg_output_dir}" \\
            --n_images {ccg_n_images}"""

        if run_command(ccg_analysis_command, "Running p_{CCG} cluster member analysis"):
            print(f"CCG analysis complete!")
            print(f"  Results saved to: {ccg_output_dir}/")
            print(f"  p_CCG results: {ccg_output_dir}/p_ccg_results.csv")
            print(f"  Diagnostic plots: {ccg_output_dir}/pccg_diagnostic_plots.png")
            print(f"  Sectors plot: {ccg_output_dir}/pccg_sectors.png")
            print(f"  Completeness/Purity: {ccg_output_dir}/pccg_completeness_purity.png")
        else:
            print("CCG analysis failed, but continuing...")
            ccg_output_dir = None
    else:
        print("Skipping CCG probability analysis (disabled at start)")

    # Final Step: Summary
    final_step_number = ccg_step_number + 1
    print(f"\n" + "="*80)
    print("ENHANCED WORKFLOW COMPLETED SUCCESSFULLY!")
    print("="*80)
    
    print(f"\nExperiment results saved to: {output_dir}")
    print("\nDirectory structure:")
    print(f"  {output_dir}/")
    print(f"    models/          - Trained model files")
    print(f"    config/          - Configuration files")
    print(f"    plots/           - Training curves and diagnostic plots")
    print(f"    evaluation/      - Test results and predictions")
    print(f"    feature_analysis/ - Feature importance analysis")
    print(f"    literature/      - Literature comparison analysis")
    print(f"    ccg_analysis/    - CCG probability analysis")
    print("\nKey files:")
    print(f"  Training curves: {dirs['plots']}/training_curves.png")
    print(f"  Best model: {model_path}")
    print(f"  Feature scaler: {scaler_path}")
    print(f"  Evaluation results: {dirs['evaluation']}/")
    if use_uq:
        print(f"  Rank-based samples: {dirs['evaluation']}/*_prediction_sample_best_rank*.png")
    else:
        print(f"  Sample predictions: {dirs['evaluation']}/*_prediction_sample_*.png")
        print(f"  Failure cases: {dirs['evaluation']}/*_failure_sample_*.png")
    print(f"  Detailed results: {dirs['evaluation']}/evaluation_results.csv")
    print(f"  Diagnostic plots: {dirs['plots']}/diagnostic_plots.png")
    print(f"  Sectors plot: {dirs['plots']}/sectors.png")
    print(f"  Rank histograms: {dirs['plots']}/rank_histograms.png")
    print(f"  Completeness/Purity: {dirs['plots']}/completeness_purity_threshold.png")
    print(f"    (tables: completeness_purity_threshold_bins.csv, completeness_purity_threshold_sweep.csv)")
    
    if use_uq:
        print(f"  Probability analysis: {dirs['evaluation']}/probability_analysis.csv")
        print(f"  Uncertainty plots: {dirs['evaluation']}/probability_analysis.png")

    # Literature comparison analysis results
    if os.path.exists(dirs['literature']):
        print(f"\n  === Literature Comparison Analysis ===")
        print(f"  Analysis directory: {dirs['literature']}/")
        print(f"  Learning curves: {dirs['literature']}/plot1_learning_curve.png")
        print(f"  Accuracy plots: {dirs['literature']}/plot2_accuracy.png")
        print(f"  Top features: {dirs['literature']}/plot3_top_features.png")
        print(f"  Feature groups: {dirs['literature']}/plot4_feature_groups.png")
        print(f"  Error CDF: {dirs['literature']}/plot5_error_cdf.png")
        print(f"  Error histogram: {dirs['literature']}/plot6_error_histogram.png")
        print(f"  Probability dist: {dirs['literature']}/plot7_probability_dist.png")
        print(f"  Uncertainty scatter: {dirs['literature']}/plot8_uncertainty_scatter.png")
        print(f"  Redshift performance: {dirs['literature']}/plot9_redshift_performance.png")

    # Feature importance analysis results
    if run_analysis and analysis_output_dir:
        print(f"\n  === Feature Importance Analysis Results ===")
        print(f"  Analysis directory: {dirs['feature_analysis']}/")
        print(f"  Feature rankings: {dirs['feature_analysis']}/csv_reports/")
        print(f"  Plots: {dirs['feature_analysis']}/plots/")
        print(f"  Summary: {dirs['feature_analysis']}/analysis_summary.txt")
    elif run_analysis:
        print(f"\n  Feature importance analysis was requested but failed to complete")

    # CCG probability analysis results
    if run_ccg_analysis and ccg_output_dir and os.path.exists(ccg_output_dir):
        print(f"\n  === CCG Probability Analysis Results ===")
        print(f"  Analysis directory: {dirs['ccg_analysis']}/")
        print(f"  p_CCG results: {dirs['ccg_analysis']}/p_ccg_results.csv")
        print(f"  Diagnostic plots: {dirs['ccg_analysis']}/pccg_diagnostic_plots.png")
        print(f"  Physical images: {dirs['ccg_analysis']}/*_pccg.png")
    elif run_ccg_analysis:
        print(f"\n  CCG probability analysis was requested but failed to complete")
    
    print(f"\nApproach: Enhanced candidate-based BCG classification")
    print(f"Dataset: {DATASET_TYPE}")
    print(f"Scripts used: {train_script}, {test_script}")
    print(f"Training: {epochs} epochs, batch_size={batch_size}, lr={lr}")
    print(f"Candidate detection: min_distance={min_distance}, threshold_rel={threshold_rel}")
    print(f"Feature extraction: patch_size={patch_size}x{patch_size} pixels")
    
    
    if use_color_features:
        print(f"Color features: RGB-based red-sequence detection enabled")
    if use_uq:
        print(f"Uncertainty quantification: threshold={detection_threshold}")
    
    # Add BCG dataset info to summary
    print(f"BCG Dataset: {bcg_arcmin_type}")
    print(f"Additional features: {use_additional_features}")
    print(f"p_RM weighting: {use_p_rm}")
    if z_range:
        print(f"Redshift filtering: {z_range}")
    if delta_mstar_z_range:
        print(f"Delta M* z filtering: {delta_mstar_z_range}")
    if use_desprior_candidates:
        print(f"DESprior candidates: enabled")
        if candidate_delta_mstar_range:
            print(f"Candidate delta_mstar filtering: {candidate_delta_mstar_range}")
    else:
        print(f"Candidate detection: automatic")
    
    print(f"\nEnhancements implemented:")
    if use_color_features:
        print("1. ✓ Color Features:")
        print("   - RGB color ratios for red-sequence identification")
        print("   - Spatial color variation analysis")
        print("   - PCA-reduced color information")
        print("   - Distinguishes red BCGs from bright white objects")
        enhancement_num = 2
    else:
        print("1. ✗ Color features (using grayscale features only)")
        enhancement_num = 2
    
    if use_uq:
        print(f"{enhancement_num}. ✓ Uncertainty quantification:")
        print("   - Probabilistic outputs (0-1 scale)")
        print("   - Detection threshold for confident predictions") 
        print("   - Uncertainty estimates for risk assessment")
        enhancement_num += 1
    else:
        print(f"{enhancement_num}. ✗ Uncertainty quantification (using deterministic scores)")
        enhancement_num += 1
    
    if run_analysis and analysis_output_dir:
        print(f"{enhancement_num}. ✓ Feature Importance Analysis:")
        print("   - Global feature importance ranking (all methods)")
        print("   - Individual sample explanations")
        print("   - Feature group analysis (morphological, color, contextual, auxiliary)")
        print("   - Comprehensive visualization reports")
        if 'shap' in analysis_methods:
            print("   - SHAP waterfall plots for individual predictions")
        if 'gradient' in analysis_methods:
            print("   - Gradient-based neural network feature importance")
        enhancement_num += 1
    elif run_analysis:
        print(f"{enhancement_num}. ⚠️ Feature Importance Analysis: requested but failed")
        enhancement_num += 1
    else:
        print(f"{enhancement_num}. ✗ Feature importance analysis (skipped)")
        enhancement_num += 1
    
    print(f"{enhancement_num}. ✓ Literature Comparison Analysis:")
    if os.path.exists(dirs['literature']):
        print("   - 9 publication-quality plots generated")
        print("   - Comparison with 4 recent papers (2022-2025)")
        print("   - Learning curves, accuracy, error distributions")
        print("   - Feature importance rankings (if available)")
        print("   - Performance by redshift analysis")
    else:
        print("   - Skipped (script not found or failed)")
    enhancement_num += 1

    print(f"{enhancement_num}. ✓ BCG Dataset Integration:")
    print(f"   - New astronomical data ({bcg_arcmin_type} scale)")
    if use_additional_features:
        print("   - Additional features: redshift, delta_mstar_z")
    if use_p_rm:
        print("   - p_RM (RedMapper centrality) probabilities for training supervision (not input features)")
    if use_desprior_candidates:
        print("   - DESprior catalog candidates")
        print("   - Advanced candidate filtering")
    else:
        print("   - Automatic candidate detection")
    if z_range or delta_mstar_z_range:
        print("   - Data filtering by physical properties")
    enhancement_num += 1

    # CCG probability analysis enhancement
    if run_ccg_analysis and ccg_output_dir and os.path.exists(ccg_output_dir):
        print(f"{enhancement_num}. ✓ CCG Probability Analysis (p_{{CCG}}):")
        print("   - Member-based cluster central galaxy probability")
        print(f"   - Search radius: {ccg_radius_kpc} kpc")
        print(f"   - Relative threshold: {ccg_relative_threshold}")
        print("   - Physical images with member overlays")
        print("   - Diagnostic plots comparing p_CCG vs bar_p")
    elif run_ccg_analysis:
        print(f"{enhancement_num}. ⚠️ CCG Probability Analysis: requested but failed")
    else:
        print(f"{enhancement_num}. ✗ CCG Probability Analysis (skipped)")

    print(f"\nTo re-run evaluation with different parameters:")
    test_cmd_simple = f"python {test_script} --model_path '{model_path}' --scaler_path '{scaler_path}'"
    if use_enhanced:
        if use_color_features:
            test_cmd_simple += " --use_color_features"
        if use_uq:
            test_cmd_simple += " --use_uq"
    test_cmd_simple += f" --use_bcg_data --bcg_arcmin_type {bcg_arcmin_type}"
    print(f"{test_cmd_simple} [other args]")
    
    print("\nWorkflow demonstration completed successfully!")
    print("All enhancements have been implemented with BCG dataset support:")
    if use_color_features:
        print("- Color feature extraction for red-sequence identification")
    if use_uq:
        print("- Uncertainty quantification with probabilistic outputs")
    if run_analysis:
        print("- Feature importance analysis with SHAP and gradient methods")
    print("- Literature comparison analysis with publication-quality plots")
    print("- BCG dataset integration with additional features")
    print("- DESprior candidate system with filtering capabilities")
    print("All existing functionality maintained with backward compatibility.")
    
    if run_analysis and analysis_output_dir:
        print(f"\nFEATURE IMPORTANCE INSIGHTS:")
        print(f"   Check feature rankings: {dirs['feature_analysis']}/csv_reports/")
        print(f"   View importance plots: {dirs['feature_analysis']}/plots/")
        print(f"   Read summary report: {dirs['feature_analysis']}/analysis_summary.txt")

    if os.path.exists(dirs['literature']):
        print(f"\nLITERATURE COMPARISON:")
        print(f"   View analysis plots: {dirs['literature']}/")
        print(f"   Compares with: Janulewicz+ 2025, Chu+ 2025, Tian+ 2024, Marini+ 2022")

    if run_ccg_analysis and ccg_output_dir and os.path.exists(ccg_output_dir):
        print(f"\nCCG PROBABILITY ANALYSIS (p_CCG):")
        print(f"   Results: {dirs['ccg_analysis']}/p_ccg_results.csv")
        print(f"   Diagnostic plots: {dirs['ccg_analysis']}/pccg_diagnostic_plots.png")
        print(f"   Physical images: {dirs['ccg_analysis']}/*_pccg.png")


if __name__ == "__main__":
    main()
