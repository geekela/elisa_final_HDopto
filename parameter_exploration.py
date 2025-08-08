"""
Parameter Exploration for Ring Attractor Model

This script provides systematic exploration of the parameter space for the ring attractor model,
allowing us to understand how different parameters affect network dynamics.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from architecture_only_model import ArchitectureOnlyRingAttractor
from chr2_only_model import ChR2OnlyModel

def explore_connectivity_parameters():
    """
    Explore how different connectivity parameters affect bump formation and stability.
    This is where we see how the network structure really matters!
    """
    print("="*70)
    print("CONNECTIVITY PARAMETER EXPLORATION")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Parameters to explore
    sigma_ee_values = [0.1, 0.2, 0.3, 0.4, 0.5]
    g_ee_values = [0.8, 1.0, 1.2, 1.4, 1.6]
    g_ie_values = [1.5, 2.0, 2.5, 3.0, 3.5]
    
    results = {}
    
    for sigma_ee in sigma_ee_values:
        for g_ee in g_ee_values:
            for g_ie in g_ie_values:
                print(f"\nTesting: σ_EE={sigma_ee}, g_EE={g_ee}, g_IE={g_ie}")
                
                # Create model with these parameters
                model = ArchitectureOnlyRingAttractor(
                    n_exc=400, n_inh=100, sigma_ee=sigma_ee, device=device
                )
                model.g_ee = g_ee
                model.g_ie = g_ie
                
                # Test bump formation
                model.reset_state()
                initial_direction = np.pi / 2
                angle_diff = model.preferred_dirs - initial_direction
                angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
                input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
                
                # Run simulation
                activities = []
                for t in range(100):
                    model(external_input=input_pattern if t < 20 else None, steps=1)
                    activities.append(model.r_e.cpu().numpy().copy())
                
                # Analyze results
                final_activity = activities[-1]
                peak_activity = np.max(final_activity)
                mean_activity = np.mean(final_activity)
                bump_width = np.degrees(model.get_bump_properties()['width_radians'])
                
                # Store results
                key = f"σ_EE={sigma_ee}, g_EE={g_ee}, g_IE={g_ie}"
                results[key] = {
                    'sigma_ee': sigma_ee,
                    'g_ee': g_ee,
                    'g_ie': g_ie,
                    'peak_activity': peak_activity,
                    'mean_activity': mean_activity,
                    'bump_width': bump_width,
                    'activities': activities
                }
                
                print(f"  Peak: {peak_activity:.3f}, Width: {bump_width:.1f}°")
    
    return results

def explore_opto_parameters():
    """
    Explore how different optogenetic parameters affect stimulation effects.
    This is the fun part where we play with light intensity and see what happens!
    """
    print("\n" + "="*70)
    print("OPTOGENETIC PARAMETER EXPLORATION")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Parameters to explore
    light_intensities = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
    activation_constants = [0.3, 0.5, 0.7, 1.0]
    max_probabilities = [0.6, 0.7, 0.8, 0.9]
    
    results = {}
    
    for activation_constant in activation_constants:
        for max_prob in max_probabilities:
            print(f"\nTesting: I₀={activation_constant}, P_max={max_prob}")
            
            # Create model with custom ChR2 parameters
            model = ChR2OnlyModel(n_exc=400, n_inh=100, device=device)
            model.chr2_properties['activation_constant'] = activation_constant
            model.chr2_properties['max_probability'] = max_prob
            
            # Test different light intensities
            for light_intensity in light_intensities:
                print(f"  Light intensity: {light_intensity} mW/mm²")
                
                # Establish baseline
                model.reset_state()
                initial_direction = np.pi / 2
                angle_diff = model.preferred_dirs - initial_direction
                angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
                input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
                
                # Pre-stimulation
                for t in range(50):
                    model(external_input=input_pattern, steps=1, light_intensity=0.0)
                
                bump_before = model.get_bump_properties()
                
                # During stimulation
                chr2_stats_during = []
                for t in range(25):
                    model(external_input=None, steps=1, light_intensity=light_intensity)
                    chr2_stats_during.append(model.get_chr2_statistics())
                
                bump_during = model.get_bump_properties()
                
                # Post-stimulation
                for t in range(50):
                    model(external_input=None, steps=1, light_intensity=0.0)
                
                bump_after = model.get_bump_properties()
                
                # Calculate metrics
                disruption_ratio = bump_during['peak_activity'] / bump_before['peak_activity']
                activity_increase = np.mean([stats['mean_opening_probability'] for stats in chr2_stats_during])
                recovery_ratio = bump_after['peak_activity'] / bump_before['peak_activity']
                
                # Store results
                key = f"I₀={activation_constant}, P_max={max_prob}, I={light_intensity}"
                results[key] = {
                    'activation_constant': activation_constant,
                    'max_probability': max_prob,
                    'light_intensity': light_intensity,
                    'disruption_ratio': disruption_ratio,
                    'activity_increase': activity_increase,
                    'recovery_ratio': recovery_ratio,
                    'bump_before': bump_before,
                    'bump_during': bump_during,
                    'bump_after': bump_after
                }
                
                print(f"    Disruption: {disruption_ratio:.3f}x, Activity: {activity_increase:.3f}")
    
    return results

def explore_network_size_effects():
    """
    Explore how network size affects dynamics and computational requirements.
    Bigger networks = more realistic but slower simulations. Let's find the sweet spot!
    """
    print("\n" + "="*70)
    print("NETWORK SIZE EXPLORATION")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Network sizes to test
    network_configs = [
        (200, 50),   # Small
        (400, 100),  # Medium
        (800, 200),  # Large
        (1200, 300), # Very large
    ]
    
    results = {}
    
    for n_exc, n_inh in network_configs:
        print(f"\nTesting network size: {n_exc} excitatory, {n_inh} inhibitory")
        
        # Create model
        model = ArchitectureOnlyRingAttractor(
            n_exc=n_exc, n_inh=n_inh, sigma_ee=0.2, device=device
        )
        
        # Test bump formation
        model.reset_state()
        initial_direction = np.pi / 2
        angle_diff = model.preferred_dirs - initial_direction
        angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
        input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
        
        # Measure performance
        import time
        start_time = time.time()
        
        activities = []
        for t in range(100):
            model(external_input=input_pattern if t < 20 else None, steps=1)
            activities.append(model.r_e.cpu().numpy().copy())
        
        simulation_time = time.time() - start_time
        
        # Analyze results
        final_activity = activities[-1]
        peak_activity = np.max(final_activity)
        bump_width = np.degrees(model.get_bump_properties()['width_radians'])
        
        # Store results
        key = f"N_exc={n_exc}, N_inh={n_inh}"
        results[key] = {
            'n_exc': n_exc,
            'n_inh': n_inh,
            'peak_activity': peak_activity,
            'bump_width': bump_width,
            'simulation_time': simulation_time,
            'memory_usage': n_exc * n_inh * 4 / 1024 / 1024,  # Approximate MB
            'activities': activities
        }
        
        print(f"  Peak: {peak_activity:.3f}, Width: {bump_width:.1f}°, Time: {simulation_time:.2f}s")
    
    return results

def create_parameter_exploration_plots(connectivity_results, opto_results, size_results):
    """
    Create comprehensive plots showing parameter exploration results.
    This is where we make all the pretty pictures to show what we found!
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Parameter Exploration Results', fontsize=16, fontweight='bold')
    
    # Plot 1: Connectivity effects on bump width
    ax1 = axes[0, 0]
    sigma_values = []
    width_values = []
    for key, data in connectivity_results.items():
        sigma_values.append(data['sigma_ee'])
        width_values.append(data['bump_width'])
    
    ax1.scatter(sigma_values, width_values, alpha=0.6)
    ax1.set_xlabel('σ_EE (E→E connectivity width)')
    ax1.set_ylabel('Bump Width (degrees)')
    ax1.set_title('Connectivity Width vs Bump Width')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Optogenetic response curves
    ax2 = axes[0, 1]
    light_intensities = []
    disruption_ratios = []
    for key, data in opto_results.items():
        if data['activation_constant'] == 0.5 and data['max_probability'] == 0.8:
            light_intensities.append(data['light_intensity'])
            disruption_ratios.append(data['disruption_ratio'])
    
    ax2.plot(light_intensities, disruption_ratios, 'o-', linewidth=2)
    ax2.set_xlabel('Light Intensity (mW/mm²)')
    ax2.set_ylabel('Disruption Ratio')
    ax2.set_title('Optogenetic Response Curve')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Network size effects
    ax3 = axes[0, 2]
    network_sizes = []
    simulation_times = []
    for key, data in size_results.items():
        network_sizes.append(data['n_exc'] + data['n_inh'])
        simulation_times.append(data['simulation_time'])
    
    ax3.plot(network_sizes, simulation_times, 'o-', linewidth=2)
    ax3.set_xlabel('Total Neurons')
    ax3.set_ylabel('Simulation Time (s)')
    ax3.set_title('Network Size vs Performance')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Parameter sensitivity heatmap
    ax4 = axes[1, 0]
    g_ee_values = sorted(list(set([data['g_ee'] for data in connectivity_results.values()])))
    g_ie_values = sorted(list(set([data['g_ie'] for data in connectivity_results.values()])))
    
    sensitivity_matrix = np.zeros((len(g_ie_values), len(g_ee_values)))
    for i, g_ie in enumerate(g_ie_values):
        for j, g_ee in enumerate(g_ee_values):
            # Find matching data
            for data in connectivity_results.values():
                if data['g_ie'] == g_ie and data['g_ee'] == g_ee:
                    sensitivity_matrix[i, j] = data['peak_activity']
                    break
    
    im = ax4.imshow(sensitivity_matrix, cmap='viridis', aspect='auto')
    ax4.set_xticks(range(len(g_ee_values)))
    ax4.set_xticklabels([f'{v:.1f}' for v in g_ee_values])
    ax4.set_yticks(range(len(g_ie_values)))
    ax4.set_yticklabels([f'{v:.1f}' for v in g_ie_values])
    ax4.set_xlabel('g_EE')
    ax4.set_ylabel('g_IE')
    ax4.set_title('Parameter Sensitivity Heatmap')
    plt.colorbar(im, ax=ax4)
    
    # Plot 5: Memory usage vs network size
    ax5 = axes[1, 1]
    network_sizes = []
    memory_usage = []
    for key, data in size_results.items():
        network_sizes.append(data['n_exc'] + data['n_inh'])
        memory_usage.append(data['memory_usage'])
    
    ax5.plot(network_sizes, memory_usage, 'o-', linewidth=2)
    ax5.set_xlabel('Total Neurons')
    ax5.set_ylabel('Memory Usage (MB)')
    ax5.set_title('Memory Requirements')
    ax5.grid(True, alpha=0.3)
    
    # Plot 6: Summary statistics
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    # Calculate summary statistics
    avg_bump_width = np.mean([data['bump_width'] for data in connectivity_results.values()])
    max_disruption = np.max([data['disruption_ratio'] for data in opto_results.values()])
    avg_simulation_time = np.mean([data['simulation_time'] for data in size_results.values()])
    
    summary_text = f"""
    PARAMETER EXPLORATION SUMMARY
    
    Connectivity Analysis:
    • Average bump width: {avg_bump_width:.1f}°
    • Tested {len(connectivity_results)} parameter combinations
    • σ_EE range: 0.1-0.5
    
    Optogenetic Analysis:
    • Maximum disruption: {max_disruption:.2f}x
    • Tested {len(opto_results)} light conditions
    • Light intensity range: 0.5-5.0 mW/mm²
    
    Performance Analysis:
    • Average simulation time: {avg_simulation_time:.2f}s
    • Network sizes tested: 250-1500 neurons
    • Memory usage: 0.1-15 MB
    """
    
    ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('parameter_exploration.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Run comprehensive parameter exploration - this is where we really dig into how everything works!"""
    print("="*70)
    print("COMPREHENSIVE PARAMETER EXPLORATION")
    print("="*70)
    
    # Run all exploration types
    print("\n1. Exploring connectivity parameters...")
    connectivity_results = explore_connectivity_parameters()
    
    print("\n2. Exploring optogenetic parameters...")
    opto_results = explore_opto_parameters()
    
    print("\n3. Exploring network size effects...")
    size_results = explore_network_size_effects()
    
    # Create comprehensive plots
    print("\n4. Creating exploration plots...")
    create_parameter_exploration_plots(connectivity_results, opto_results, size_results)
    
    print(f"\n" + "="*70)
    print("PARAMETER EXPLORATION COMPLETE!")
    print("="*70)
    print(f"Generated visualization: parameter_exploration.png")
    print(f"Tested {len(connectivity_results)} connectivity configurations")
    print(f"Tested {len(opto_results)} optogenetic configurations")
    print(f"Tested {len(size_results)} network sizes")
    print("="*70)

if __name__ == "__main__":
    main() 