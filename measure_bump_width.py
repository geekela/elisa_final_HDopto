"""
Measure bump width and compare to biological standards.

This script measures the Full Width at Half Maximum (FWHM) of activity bumps
in our ring attractor model and compares it to the biological standard of
~49 degrees found in anterior dorsal nucleus (ADN) head direction cells.

Reference: Yoganarasimha et al. (2006) - "Head Direction Cell Representations 
Maintain Internal Coherence during Conflicting Proximal and Distal Cue Rotations"
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from architecture_only_model import ArchitectureOnlyRingAttractor
from scale_independent_model import ScaleIndependentRingAttractor

def measure_bump_width_fwhm(model, direction_rad=None, n_trials=5):
    """
    Measure the Full Width at Half Maximum (FWHM) of activity bumps.
    
    Args:
        model: The ring attractor model
        direction_rad: Direction to test (if None, tests multiple directions)
        n_trials: Number of trials to average over
        
    Returns:
        Dictionary with FWHM statistics in degrees
    """
    if direction_rad is None:
        # Test multiple directions for robustness
        test_directions = [0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi, 5*np.pi/4, 3*np.pi/2, 7*np.pi/4]
    else:
        test_directions = [direction_rad]
    
    all_fwhm = []
    
    for trial in range(n_trials):
        for test_dir in test_directions:
            # Reset model
            model.reset_state()
            
            # Create input at this direction
            angle_diff = model.preferred_dirs - test_dir
            angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
            input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
            
            # Apply input and let bump form
            for _ in range(50):
                model(external_input=input_pattern, steps=1)
            
            # Let bump stabilize without input
            for _ in range(30):
                model(external_input=None, steps=1)
            
            # Measure FWHM
            activity = model.r_e.cpu().numpy()
            max_activity = np.max(activity)
            
            if max_activity > 0.01:  # Check for meaningful activity
                half_max = max_activity / 2
                above_half = activity > half_max
                
                # Calculate angular extent
                active_indices = np.where(above_half)[0]
                if len(active_indices) > 0:
                    # Convert to angles
                    active_angles = model.preferred_dirs.cpu().numpy()[active_indices]
                    
                    # Calculate angular span
                    if len(active_angles) > 1:
                        # Find the peak angle
                        peak_idx = np.argmax(activity)
                        peak_angle = model.preferred_dirs.cpu().numpy()[peak_idx]
                        
                        # Calculate angular distances from peak
                        angular_distances = []
                        for angle in active_angles:
                            # Calculate shortest angular distance
                            diff = angle - peak_angle
                            # Handle circular wraparound
                            if diff > np.pi:
                                diff = diff - 2*np.pi
                            elif diff < -np.pi:
                                diff = diff + 2*np.pi
                            angular_distances.append(abs(diff))
                        
                        # FWHM is twice the maximum distance from peak
                        fwhm_rad = 2 * max(angular_distances)
                        fwhm_deg = np.degrees(fwhm_rad)
                        all_fwhm.append(fwhm_deg)
    
    if not all_fwhm:
        return {'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'values': []}
    
    return {
        'mean': np.mean(all_fwhm),
        'std': np.std(all_fwhm),
        'min': np.min(all_fwhm),
        'max': np.max(all_fwhm),
        'values': all_fwhm
    }

def compare_to_biological_standard():
    """
    Compare our model's bump width to the biological standard of ~49 degrees.
    """
    print("="*70)
    print("MEASURING BUMP WIDTH vs. BIOLOGICAL STANDARD")
    print("="*70)
    print("Biological Reference: Yoganarasimha et al. (2006)")
    print("ADN Head Direction Cells: ~49 degrees FWHM")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test different model configurations
    models_to_test = [
        {
            'name': 'Default Architecture-Only Model',
            'model_class': ArchitectureOnlyRingAttractor,
            'params': {'n_exc': 100, 'n_inh': 25, 'sigma_ee': 0.3}
        },
        {
            'name': 'Optimized Architecture-Only Model',
            'model_class': ArchitectureOnlyRingAttractor,
            'params': {'n_exc': 100, 'n_inh': 25, 'sigma_ee': 0.2, 'tau_e': 25.0}
        },
        {
            'name': 'Scale-Independent Model (n=100)',
            'model_class': ScaleIndependentRingAttractor,
            'params': {'n_exc': 100, 'n_inh': 25, 'sigma_ee': 0.2, 'tau_e': 25.0}
        },
        {
            'name': 'Scale-Independent Model (n=400)',
            'model_class': ScaleIndependentRingAttractor,
            'params': {'n_exc': 400, 'n_inh': 100, 'sigma_ee': 0.2, 'tau_e': 25.0}
        }
    ]
    
    results = {}
    
    for config in models_to_test:
        print(f"\n--- Testing {config['name']} ---")
        
        # Create model
        model = config['model_class'](
            device=device,
            **config['params']
        )
        
        # Set optimal parameters if using optimized model
        if 'Optimized' in config['name'] or 'Scale-Independent' in config['name']:
            model.g_ee = 1.4
            model.g_ie = 2.0
            model.noise_rate_e = 0.01
            model.g_ei = 1.5
        
        # Measure bump width
        fwhm_stats = measure_bump_width_fwhm(model, n_trials=3)
        
        # Calculate difference from biological standard
        biological_standard = 49.0  # degrees
        difference = fwhm_stats['mean'] - biological_standard
        
        print(f"  - Mean FWHM: {fwhm_stats['mean']:.1f} ± {fwhm_stats['std']:.1f} degrees")
        print(f"  - Range: {fwhm_stats['min']:.1f}° - {fwhm_stats['max']:.1f}°")
        print(f"  - Difference from ADN standard: {difference:+.1f} degrees")
        
        # Evaluate biological realism
        if abs(difference) < 10:
            print(f"  - GOOD: Within ±10° of biological standard")
        elif abs(difference) < 20:
            print(f"  - ACCEPTABLE: Within ±20° of biological standard")
        else:
            print(f"  - POOR: More than ±20° from biological standard")
        
        results[config['name']] = fwhm_stats
    
    # Create comparison plot
    print(f"\n--- Creating Comparison Plot ---")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: FWHM comparison
    model_names = list(results.keys())
    means = [results[name]['mean'] for name in model_names]
    stds = [results[name]['std'] for name in model_names]
    
    x_pos = np.arange(len(model_names))
    bars = ax1.bar(x_pos, means, yerr=stds, capsize=5, alpha=0.7)
    
    # Color bars based on biological realism
    for i, (bar, mean) in enumerate(zip(bars, means)):
        diff = abs(mean - 49.0)
        if diff < 10:
            bar.set_color('green')
        elif diff < 20:
            bar.set_color('orange')
        else:
            bar.set_color('red')
    
    ax1.axhline(y=49, color='black', linestyle='--', linewidth=2, label='ADN Standard (49°)')
    ax1.set_xlabel('Model Configuration')
    ax1.set_ylabel('Bump Width FWHM (degrees)')
    ax1.set_title('Bump Width vs. Biological Standard')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([name.split('(')[0].strip() for name in model_names], rotation=45, ha='right')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Detailed FWHM distribution for best model
    best_model_name = min(results.keys(), key=lambda x: abs(results[x]['mean'] - 49.0))
    best_fwhm_values = results[best_model_name]['values']
    
    ax2.hist(best_fwhm_values, bins=15, alpha=0.7, color='blue', edgecolor='black')
    ax2.axvline(x=49, color='red', linestyle='--', linewidth=2, label='ADN Standard')
    ax2.axvline(x=results[best_model_name]['mean'], color='green', linestyle='-', linewidth=2, label='Model Mean')
    ax2.set_xlabel('FWHM (degrees)')
    ax2.set_ylabel('Frequency')
    ax2.set_title(f'FWHM Distribution: {best_model_name}')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('bump_width_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ...plot saved to 'bump_width_comparison.png'")
    
    # Summary
    print(f"\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    best_model = min(results.keys(), key=lambda x: abs(results[x]['mean'] - 49.0))
    best_diff = abs(results[best_model]['mean'] - 49.0)
    
    print(f"Best model: {best_model}")
    print(f"FWHM: {results[best_model]['mean']:.1f} ± {results[best_model]['std']:.1f} degrees")
    print(f"Difference from ADN standard: {best_diff:.1f} degrees")
    
    if best_diff < 10:
        print(" EXCELLENT: Model produces biologically realistic bump widths!")
    elif best_diff < 20:
        print("  OK: Model bump width is reasonably close to biological standard")
    else:
        print(" NEEDS IMPROVEMENT: Model bump width differs significantly from biological standard")
    
    print("="*70)

if __name__ == '__main__':
    compare_to_biological_standard() 