"""
Simple Optogenetic Activity Visualization

A focused visualization showing neuronal activity before, during, and after
ChR2 optogenetic stimulation.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from chr2_only_model import ChR2OnlyModel

def create_simple_opto_visualization():
    """
    Create a simple, focused visualization of optogenetic effects.
    """
    print("="*60)
    print("SIMPLE OPTOGENETIC ACTIVITY VISUALIZATION")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create ChR2-only model
    model = ChR2OnlyModel(n_exc=400, n_inh=100, sigma_ee=0.2, device=device)
    model.g_ee = 1.4
    model.g_ie = 2.0
    model.noise_rate_e = 0.01
    model.g_ei = 1.5
    
    # Simulation parameters
    light_intensity = 2.0  # mW/mm²
    print(f"Light intensity: {light_intensity} mW/mm²")
    
    # Initialize and establish stable bump
    model.reset_state()
    
    # Create directional input
    initial_direction = np.pi / 2  # 90 degrees
    angle_diff = model.preferred_dirs - initial_direction
    angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
    input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
    
    print(f"\nPhase 1: Establishing stable activity bump...")
    
    # Pre-stimulation: Establish stable bump
    for t in range(50):
        model(external_input=input_pattern, steps=1, light_intensity=0.0)
    
    pre_activity = model.r_e.cpu().numpy()
    bump_before = model.get_bump_properties()
    fwhm_before = np.degrees(bump_before['width_radians'])
    
    print(f"   Stable bump: Peak={bump_before['peak_activity']:.3f}, Width={fwhm_before:.1f}°")
    
    print(f"\nPhase 2: Applying ChR2 stimulation...")
    
    # During stimulation: Apply optogenetic stimulation
    chr2_stats_during = []
    for t in range(25):
        model(external_input=None, steps=1, light_intensity=light_intensity)
        chr2_stats_during.append(model.get_chr2_statistics())
    
    during_activity = model.r_e.cpu().numpy()
    bump_during = model.get_bump_properties()
    fwhm_during = np.degrees(bump_during['width_radians'])
    mean_chr2_prob = np.mean([stats['mean_opening_probability'] for stats in chr2_stats_during])
    mean_fraction_open = np.mean([stats['fraction_open_channels'] for stats in chr2_stats_during])
    
    print(f"   Stimulation: ChR2 prob={mean_chr2_prob:.3f}, Open channels={mean_fraction_open:.3f}")
    print(f"  Bump during: Peak={bump_during['peak_activity']:.3f}, Width={fwhm_during:.1f}°")
    
    print(f"\nPhase 3: Recovery after stimulation...")
    
    # Post-stimulation: Recovery
    for t in range(50):
        model(external_input=None, steps=1, light_intensity=0.0)
    
    post_activity = model.r_e.cpu().numpy()
    bump_after = model.get_bump_properties()
    fwhm_after = np.degrees(bump_after['width_radians'])
    
    print(f"  Recovery: Peak={bump_after['peak_activity']:.3f}, Width={fwhm_after:.1f}°")
    
    # Calculate key metrics
    disruption_ratio = bump_during['peak_activity'] / bump_before['peak_activity']
    activity_increase = np.mean(during_activity) / np.mean(pre_activity)
    recovery_ratio = bump_after['peak_activity'] / bump_before['peak_activity']
    
    print(f"\nKey Metrics:")
    print(f"  - Disruption ratio: {disruption_ratio:.3f}x")
    print(f"  - Activity increase: {activity_increase:.3f}x")
    print(f"  - Recovery ratio: {recovery_ratio:.3f}x")
    
    # Create visualization
    create_simple_visualization(pre_activity, during_activity, post_activity, 
                              model, light_intensity, bump_before, bump_during, bump_after,
                              fwhm_before, fwhm_during, fwhm_after,
                              disruption_ratio, activity_increase, recovery_ratio,
                              chr2_stats_during)
    
    return {
        'pre_activity': pre_activity,
        'during_activity': during_activity,
        'post_activity': post_activity,
        'disruption_ratio': disruption_ratio,
        'activity_increase': activity_increase,
        'recovery_ratio': recovery_ratio
    }

def create_simple_visualization(pre_activity, during_activity, post_activity,
                              model, light_intensity, bump_before, bump_during, bump_after,
                              fwhm_before, fwhm_during, fwhm_after,
                              disruption_ratio, activity_increase, recovery_ratio,
                              chr2_stats_during):
    """
    Create a simple, focused visualization.
    """
    # Set up the figure
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Neuronal Activity: Before, During, and After Optogenetic Stimulation', 
                 fontsize=18, fontweight='bold')
    
    # Convert angles to degrees
    angles_deg = np.degrees(model.preferred_dirs.cpu().numpy())
    
    # Plot 1: Activity profiles comparison
    ax1 = axes[0, 0]
    ax1.plot(angles_deg, pre_activity, 'b-', linewidth=3, label='Before', alpha=0.8)
    ax1.plot(angles_deg, during_activity, 'r-', linewidth=3, label='During', alpha=0.8)
    ax1.plot(angles_deg, post_activity, 'g-', linewidth=3, label='After', alpha=0.8)
    ax1.set_xlabel('Preferred Direction (degrees)')
    ax1.set_ylabel('Neuronal Activity')
    ax1.set_title('Activity Profiles Comparison', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Peak activity comparison
    ax2 = axes[0, 1]
    phases = ['Before', 'During', 'After']
    peak_activities = [bump_before['peak_activity'], bump_during['peak_activity'], bump_after['peak_activity']]
    colors = ['blue', 'red', 'green']
    
    bars = ax2.bar(phases, peak_activities, color=colors, alpha=0.7)
    ax2.set_ylabel('Peak Activity')
    ax2.set_title('Peak Activity Comparison', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, value in zip(bars, peak_activities):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 3: Bump width comparison
    ax3 = axes[1, 0]
    fwhm_values = [fwhm_before, fwhm_during, fwhm_after]
    
    bars = ax3.bar(phases, fwhm_values, color=colors, alpha=0.7)
    ax3.set_ylabel('Bump Width (FWHM, degrees)')
    ax3.set_title('Bump Width Comparison', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, value in zip(bars, fwhm_values):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{value:.1f}°', ha='center', va='bottom', fontweight='bold')
    
    # Plot 4: Key metrics summary
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Create summary text
    summary_text = f"""
    OPTOGENETIC STIMULATION SUMMARY
    
    Light Intensity: {light_intensity} mW/mm²
    
    BEFORE STIMULATION:
    • Peak Activity: {bump_before['peak_activity']:.3f}
    • Bump Width: {fwhm_before:.1f}°
    • Mean Activity: {np.mean(pre_activity):.3f}
    
    DURING STIMULATION:
    • Peak Activity: {bump_during['peak_activity']:.3f}
    • Bump Width: {fwhm_during:.1f}°
    • Mean Activity: {np.mean(during_activity):.3f}
    • ChR2 Opening: {np.mean([stats['mean_opening_probability'] for stats in chr2_stats_during]):.3f}
    
    AFTER STIMULATION:
    • Peak Activity: {bump_after['peak_activity']:.3f}
    • Bump Width: {fwhm_after:.1f}°
    • Mean Activity: {np.mean(post_activity):.3f}
    
    KEY METRICS:
    • Disruption: {disruption_ratio:.3f}x
    • Activity Increase: {activity_increase:.3f}x
    • Recovery: {recovery_ratio:.3f}x
    """
    
    ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes, fontsize=11,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('simple_opto_visualization.png', dpi=300, bbox_inches='tight')
    print(f"Simple visualization saved as 'simple_opto_visualization.png'")
    plt.show()

def main():
    """Run the simple optogenetic visualization."""
    print("="*60)
    print("SIMPLE OPTOGENETIC VISUALIZATION")
    print("="*60)
    
    results = create_simple_opto_visualization()
    
    print(f"\n" + "="*60)
    print("VISUALIZATION COMPLETE!")
    print("="*60)
    print(f"Generated visualization: simple_opto_visualization.png")
    print(f"\nKey findings:")
    print(f"  - Disruption ratio: {results['disruption_ratio']:.3f}x")
    print(f"  - Activity increase: {results['activity_increase']:.3f}x")
    print(f"  - Recovery ratio: {results['recovery_ratio']:.3f}x")
    print("="*60)

if __name__ == "__main__":
    main() 