"""
Visualize Neuronal Activity Before, During, and After Optogenetics

This script creates comprehensive visualizations showing how ChR2 optogenetic
stimulation affects neuronal activity in the ring attractor network.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from chr2_only_model import ChR2OnlyModel

def create_opto_activity_visualization():
    """
    Create comprehensive visualization of neuronal activity before, during, and after optogenetics.
    """
    print("="*70)
    print("VISUALIZING NEURONAL ACTIVITY: BEFORE, DURING, AND AFTER OPTOGENETICS")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create ChR2-only model
    model = ChR2OnlyModel(
        n_exc=400,
        n_inh=100,
        sigma_ee=0.2,
        device=device
    )
    model.g_ee = 1.4
    model.g_ie = 2.0
    model.noise_rate_e = 0.01
    model.g_ei = 1.5
    
    # Simulation parameters
    light_intensity = 2.0  # mW/mm² - moderate stimulation
    pre_stimulation_steps = 100
    stimulation_steps = 50
    post_stimulation_steps = 100
    
    print(f"\nSimulation Parameters:")
    print(f"  - Light intensity: {light_intensity} mW/mm²")
    print(f"  - Pre-stimulation: {pre_stimulation_steps} steps")
    print(f"  - During stimulation: {stimulation_steps} steps")
    print(f"  - Post-stimulation: {post_stimulation_steps} steps")
    
    # Initialize model
    model.reset_state()
    
    # Establish stable bump
    print(f"\n Establishing stable activity bump...")
    initial_direction = np.pi / 2  # 90 degrees
    angle_diff = model.preferred_dirs - initial_direction
    angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
    input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
    
    # Pre-stimulation phase
    pre_activities = []
    pre_chr2_stats = []
    
    for t in range(pre_stimulation_steps):
        model(external_input=input_pattern, steps=1, light_intensity=0.0)
        pre_activities.append(model.r_e.cpu().numpy().copy())
        pre_chr2_stats.append(model.get_chr2_statistics())
    
    bump_before = model.get_bump_properties()
    fwhm_before = np.degrees(bump_before['width_radians'])
    print(f"   Stable bump formed: Peak={bump_before['peak_activity']:.3f}, Width={fwhm_before:.1f}°")
    
    # During stimulation phase
    print(f"\n Applying ChR2 stimulation...")
    during_activities = []
    during_chr2_stats = []
    
    for t in range(stimulation_steps):
        model(external_input=None, steps=1, light_intensity=light_intensity)
        during_activities.append(model.r_e.cpu().numpy().copy())
        during_chr2_stats.append(model.get_chr2_statistics())
    
    bump_during = model.get_bump_properties()
    fwhm_during = np.degrees(bump_during['width_radians'])
    mean_chr2_prob = np.mean([stats['mean_opening_probability'] for stats in during_chr2_stats])
    mean_fraction_open = np.mean([stats['fraction_open_channels'] for stats in during_chr2_stats])
    
    print(f"   Stimulation applied: ChR2 prob={mean_chr2_prob:.3f}, Open channels={mean_fraction_open:.3f}")
    print(f"   Bump during: Peak={bump_during['peak_activity']:.3f}, Width={fwhm_during:.1f}°")
    
    # Post-stimulation phase
    print(f"\n Recovery phase...")
    post_activities = []
    post_chr2_stats = []
    
    for t in range(post_stimulation_steps):
        model(external_input=None, steps=1, light_intensity=0.0)
        post_activities.append(model.r_e.cpu().numpy().copy())
        post_chr2_stats.append(model.get_chr2_statistics())
    
    bump_after = model.get_bump_properties()
    fwhm_after = np.degrees(bump_after['width_radians'])
    print(f"   Recovery complete: Peak={bump_after['peak_activity']:.3f}, Width={fwhm_after:.1f}°")
    
    # Calculate metrics
    disruption_ratio = bump_during['peak_activity'] / bump_before['peak_activity']
    activity_increase = np.mean(during_activities) / np.mean(pre_activities)
    recovery_ratio = bump_after['peak_activity'] / bump_before['peak_activity']
    
    print(f"\n Key Metrics:")
    print(f"  - Disruption ratio: {disruption_ratio:.3f}x")
    print(f"  - Activity increase: {activity_increase:.3f}x")
    print(f"  - Recovery ratio: {recovery_ratio:.3f}x")
    
    # Create comprehensive visualization
    create_comprehensive_visualization(
        pre_activities, during_activities, post_activities,
        pre_chr2_stats, during_chr2_stats, post_chr2_stats,
        model, light_intensity, bump_before, bump_during, bump_after,
        disruption_ratio, activity_increase, recovery_ratio,
        pre_stimulation_steps, stimulation_steps, post_stimulation_steps
    )
    
    return {
        'pre_activities': pre_activities,
        'during_activities': during_activities,
        'post_activities': post_activities,
        'bump_before': bump_before,
        'bump_during': bump_during,
        'bump_after': bump_after,
        'disruption_ratio': disruption_ratio,
        'activity_increase': activity_increase,
        'recovery_ratio': recovery_ratio
    }

def create_comprehensive_visualization(pre_activities, during_activities, post_activities,
                                    pre_chr2_stats, during_chr2_stats, post_chr2_stats,
                                    model, light_intensity, bump_before, bump_during, bump_after,
                                    disruption_ratio, activity_increase, recovery_ratio,
                                    pre_stimulation_steps, stimulation_steps, post_stimulation_steps):
    """
    Create comprehensive visualization of all phases.
    """
    # Convert width from radians to degrees
    fwhm_before = np.degrees(bump_before['width_radians'])
    fwhm_during = np.degrees(bump_during['width_radians'])
    fwhm_after = np.degrees(bump_after['width_radians'])
    # Set up the figure
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 0.5], hspace=0.3, wspace=0.3)
    
    # Custom colormap for activity
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    activity_cmap = LinearSegmentedColormap.from_list('activity_cmap', colors)
    
    # 1. Activity heatmaps for each phase
    print(f"\nCreating activity heatmaps...")
    
    # Calculate global color scale for all heatmaps
    pre_activity_matrix = np.array(pre_activities[-20:])  # Last 20 time steps
    during_activity_matrix = np.array(during_activities)
    post_activity_matrix = np.array(post_activities[:20])  # First 20 time steps
    
    # Find global min and max for consistent color scaling
    all_activities = [pre_activity_matrix, during_activity_matrix, post_activity_matrix]
    global_min = min([np.min(matrix) for matrix in all_activities])
    global_max = max([np.max(matrix) for matrix in all_activities])
    
    # Pre-stimulation heatmap
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.imshow(pre_activity_matrix.T, aspect='auto', cmap=activity_cmap, 
                     extent=[0, pre_activity_matrix.shape[0], 0, model.n_exc],
                     vmin=global_min, vmax=global_max)
    ax1.set_title('Before Optogenetics', fontsize=14, fontweight='bold', color='#1f77b4')
    ax1.set_ylabel('Neuron Index')
    ax1.set_xlabel('Time Steps')
    plt.colorbar(im1, ax=ax1, label='Activity')
    
    # During stimulation heatmap
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(during_activity_matrix.T, aspect='auto', cmap=activity_cmap,
                     extent=[0, during_activity_matrix.shape[0], 0, model.n_exc],
                     vmin=global_min, vmax=global_max)
    ax2.set_title('During Optogenetics', fontsize=14, fontweight='bold', color='#ff7f0e')
    ax2.set_xlabel('Time Steps')
    plt.colorbar(im2, ax=ax2, label='Activity')
    
    # Post-stimulation heatmap
    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.imshow(post_activity_matrix.T, aspect='auto', cmap=activity_cmap,
                     extent=[0, post_activity_matrix.shape[0], 0, model.n_exc],
                     vmin=global_min, vmax=global_max)
    ax3.set_title('After Optogenetics', fontsize=14, fontweight='bold', color='#2ca02c')
    ax3.set_xlabel('Time Steps')
    plt.colorbar(im3, ax=ax3, label='Activity')
    
    # 2. Activity profiles at key time points
    print(f" Creating activity profiles...")
    
    ax4 = fig.add_subplot(gs[1, :])
    
    # Get activity at key time points
    pre_activity = pre_activities[-1]  # Last pre-stimulation
    during_activity = during_activities[stimulation_steps//2]  # Middle of stimulation
    post_activity = post_activities[post_stimulation_steps//2]  # Middle of recovery
    
    # Convert to degrees for x-axis
    angles_deg = np.degrees(model.preferred_dirs.cpu().numpy())
    
    ax4.plot(angles_deg, pre_activity, 'b-', linewidth=2, label='Before', alpha=0.8)
    ax4.plot(angles_deg, during_activity, 'r-', linewidth=2, label='During', alpha=0.8)
    ax4.plot(angles_deg, post_activity, 'g-', linewidth=2, label='After', alpha=0.8)
    
    ax4.set_xlabel('Preferred Direction (degrees)')
    ax4.set_ylabel('Neuronal Activity')
    ax4.set_title('Activity Profiles at Key Time Points', fontsize=16, fontweight='bold')
    ax4.legend(fontsize=12)
    ax4.grid(True, alpha=0.3)
    
    # Add phase indicators
    ax4.axvspan(0, 360, alpha=0.1, color='blue', label='Pre-stimulation')
    ax4.axvspan(0, 360, alpha=0.1, color='red', label='During stimulation')
    ax4.axvspan(0, 360, alpha=0.1, color='green', label='Post-stimulation')
    
    # 3. ChR2 channel statistics over time
    print(f" Creating ChR2 statistics...")
    
    ax5 = fig.add_subplot(gs[2, 0])
    
    # Extract time series data
    time_points = np.arange(len(pre_chr2_stats) + len(during_chr2_stats) + len(post_chr2_stats))
    opening_probs = ([stats['mean_opening_probability'] for stats in pre_chr2_stats] +
                    [stats['mean_opening_probability'] for stats in during_chr2_stats] +
                    [stats['mean_opening_probability'] for stats in post_chr2_stats])
    fraction_open = ([stats['fraction_open_channels'] for stats in pre_chr2_stats] +
                    [stats['fraction_open_channels'] for stats in during_chr2_stats] +
                    [stats['fraction_open_channels'] for stats in post_chr2_stats])
    
    ax5.plot(time_points, opening_probs, 'b-', linewidth=2, label='Opening Probability')
    ax5.plot(time_points, fraction_open, 'r--', linewidth=2, label='Fraction Open')
    ax5.axvline(x=len(pre_chr2_stats), color='orange', linestyle='--', alpha=0.7, label='Stimulation Start')
    ax5.axvline(x=len(pre_chr2_stats) + len(during_chr2_stats), color='green', linestyle='--', alpha=0.7, label='Stimulation End')
    ax5.set_xlabel('Time Steps')
    ax5.set_ylabel('Probability/Fraction')
    ax5.set_title('ChR2 Channel Statistics', fontsize=14, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 4. Bump properties over time
    ax6 = fig.add_subplot(gs[2, 1])
    
    # Calculate bump properties for each phase
    pre_peaks = [np.max(activity) for activity in pre_activities[-20:]]
    during_peaks = [np.max(activity) for activity in during_activities]
    post_peaks = [np.max(activity) for activity in post_activities[:20]]
    
    all_peaks = pre_peaks + during_peaks + post_peaks
    peak_time_points = np.arange(len(all_peaks))
    
    ax6.plot(peak_time_points[:len(pre_peaks)], pre_peaks, 'b-', linewidth=2, label='Pre-stimulation')
    ax6.plot(peak_time_points[len(pre_peaks):len(pre_peaks)+len(during_peaks)], during_peaks, 'r-', linewidth=2, label='During stimulation')
    ax6.plot(peak_time_points[len(pre_peaks)+len(during_peaks):], post_peaks, 'g-', linewidth=2, label='Post-stimulation')
    ax6.axvline(x=len(pre_peaks), color='orange', linestyle='--', alpha=0.7)
    ax6.axvline(x=len(pre_peaks) + len(during_peaks), color='green', linestyle='--', alpha=0.7)
    ax6.set_xlabel('Time Steps')
    ax6.set_ylabel('Peak Activity')
    ax6.set_title('Bump Peak Activity Over Time', fontsize=14, fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # 5. Network-wide activity statistics
    ax7 = fig.add_subplot(gs[2, 2])
    
    # Calculate mean activity for each phase
    pre_mean = [np.mean(activity) for activity in pre_activities[-20:]]
    during_mean = [np.mean(activity) for activity in during_activities]
    post_mean = [np.mean(activity) for activity in post_activities[:20]]
    
    all_means = pre_mean + during_mean + post_mean
    mean_time_points = np.arange(len(all_means))
    
    ax7.plot(mean_time_points[:len(pre_mean)], pre_mean, 'b-', linewidth=2, label='Pre-stimulation')
    ax7.plot(mean_time_points[len(pre_mean):len(pre_mean)+len(during_mean)], during_mean, 'r-', linewidth=2, label='During stimulation')
    ax7.plot(mean_time_points[len(pre_mean)+len(during_mean):], post_mean, 'g-', linewidth=2, label='Post-stimulation')
    ax7.axvline(x=len(pre_mean), color='orange', linestyle='--', alpha=0.7)
    ax7.axvline(x=len(pre_mean) + len(during_mean), color='green', linestyle='--', alpha=0.7)
    ax7.set_xlabel('Time Steps')
    ax7.set_ylabel('Mean Activity')
    ax7.set_title('Network-Wide Mean Activity', fontsize=14, fontweight='bold')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    # 6. Summary statistics
    ax8 = fig.add_subplot(gs[3, :])
    ax8.axis('off')
    
    # Create summary text
    summary_text = f"""
    OPTOGENETIC STIMULATION SUMMARY
    
    Light Intensity: {light_intensity} mW/mm²
    
    BEFORE STIMULATION:
    • Peak Activity: {bump_before['peak_activity']:.3f}
    • Bump Width (FWHM): {fwhm_before:.1f}°
    • Mean Activity: {np.mean(pre_activities):.3f}
    
    DURING STIMULATION:
    • Peak Activity: {bump_during['peak_activity']:.3f}
    • Bump Width (FWHM): {fwhm_during:.1f}°
    • Mean Activity: {np.mean(during_activities):.3f}
    • ChR2 Opening Probability: {np.mean([stats['mean_opening_probability'] for stats in during_chr2_stats]):.3f}
    • Fraction Open Channels: {np.mean([stats['fraction_open_channels'] for stats in during_chr2_stats]):.3f}
    
    AFTER STIMULATION:
    • Peak Activity: {bump_after['peak_activity']:.3f}
    • Bump Width (FWHM): {fwhm_after:.1f}°
    • Mean Activity: {np.mean(post_activities):.3f}
    
    KEY METRICS:
    • Disruption Ratio: {disruption_ratio:.3f}x
    • Activity Increase: {activity_increase:.3f}x
    • Recovery Ratio: {recovery_ratio:.3f}x
    """
    
    ax8.text(0.05, 0.95, summary_text, transform=ax8.transAxes, fontsize=12,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
    
    # Add title
    fig.suptitle('Neuronal Activity: Before, During, and After Optogenetic Stimulation', 
                 fontsize=20, fontweight='bold', y=0.98)
    
    # Save the figure
    plt.savefig('opto_activity_phases.png', dpi=300, bbox_inches='tight')
    print(f" Visualization saved as 'opto_activity_phases.png'")
    
    plt.show()

def create_phase_comparison_plot():
    """
    Create a focused comparison plot showing the three phases side by side.
    """
    print(f"\n Creating phase comparison plot...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model and run simulation
    model = ChR2OnlyModel(n_exc=400, n_inh=100, sigma_ee=0.2, device=device)
    model.g_ee = 1.4
    model.g_ie = 2.0
    model.noise_rate_e = 0.01
    model.g_ei = 1.5
    
    # Run simulation
    model.reset_state()
    
    # Establish bump
    initial_direction = np.pi / 2
    angle_diff = model.preferred_dirs - initial_direction
    angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
    input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
    
    # Pre-stimulation
    for t in range(50):
        model(external_input=input_pattern, steps=1, light_intensity=0.0)
    pre_activity = model.r_e.cpu().numpy()
    
    # During stimulation
    for t in range(25):
        model(external_input=None, steps=1, light_intensity=2.0)
    during_activity = model.r_e.cpu().numpy()
    
    # Post-stimulation
    for t in range(50):
        model(external_input=None, steps=1, light_intensity=0.0)
    post_activity = model.r_e.cpu().numpy()
    
    # Create comparison plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    angles_deg = np.degrees(model.preferred_dirs.cpu().numpy())
    
    # Calculate the same Y-axis limits for all plots
    all_activities = [pre_activity, during_activity, post_activity]
    max_activity = max([np.max(activity) for activity in all_activities])
    min_activity = min([np.min(activity) for activity in all_activities])
    y_margin = (max_activity - min_activity) * 0.1  # 10% margin
    
    # Pre-stimulation
    axes[0].plot(angles_deg, pre_activity, 'b-', linewidth=3, alpha=0.8)
    axes[0].set_title('Before Optogenetics', fontsize=16, fontweight='bold', color='blue')
    axes[0].set_xlabel('Preferred Direction (degrees)')
    axes[0].set_ylabel('Neuronal Activity')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(min_activity - y_margin, max_activity + y_margin)
    
    # During stimulation
    axes[1].plot(angles_deg, during_activity, 'r-', linewidth=3, alpha=0.8)
    axes[1].set_title('During Optogenetics', fontsize=16, fontweight='bold', color='red')
    axes[1].set_xlabel('Preferred Direction (degrees)')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(min_activity - y_margin, max_activity + y_margin)
    
    # Post-stimulation
    axes[2].plot(angles_deg, post_activity, 'g-', linewidth=3, alpha=0.8)
    axes[2].set_title('After Optogenetics', fontsize=16, fontweight='bold', color='green')
    axes[2].set_xlabel('Preferred Direction (degrees)')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim(min_activity - y_margin, max_activity + y_margin)
    
    # Add statistics
    for i, (activity, title) in enumerate([(pre_activity, 'Before'), (during_activity, 'During'), (post_activity, 'After')]):
        peak = np.max(activity)
        mean = np.mean(activity)
        axes[i].text(0.05, 0.95, f'Peak: {peak:.3f}\nMean: {mean:.3f}', 
                    transform=axes[i].transAxes, fontsize=12,
                    verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", 
                    facecolor="white", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('opto_phase_comparison.png', dpi=300, bbox_inches='tight')
    print(f" Phase comparison saved as 'opto_phase_comparison.png'")
    plt.show()

def main():
    """Run the comprehensive optogenetic activity visualization."""
    print("="*70)
    print("COMPREHENSIVE OPTOGENETIC ACTIVITY VISUALIZATION")
    print("="*70)
    
    # Create main visualization
    results = create_opto_activity_visualization()
    
    # Create phase comparison
    create_phase_comparison_plot()
    
    print(f"\n" + "="*70)
    print("VISUALIZATION COMPLETE!")
    print("="*70)
    print(f" Generated visualizations:")
    print(f"  - opto_activity_phases.png (comprehensive analysis)")
    print(f"  - opto_phase_comparison.png (focused comparison)")
    print(f"\n Key findings:")
    print(f"  - Disruption ratio: {results['disruption_ratio']:.3f}x")
    print(f"  - Activity increase: {results['activity_increase']:.3f}x")
    print(f"  - Recovery ratio: {results['recovery_ratio']:.3f}x")
    print("="*70)

if __name__ == "__main__":
    main() 