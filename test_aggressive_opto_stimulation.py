"""
Test aggressive optogenetic stimulation and different input protocols.

This script implements the next steps for optogenetics:
1. Test "aggressive" values that disrupt ring attractor dynamics
2. Add standardized directional input protocols
3. Test different global stimulation patterns
4. Compare effects of different stimulation strengths
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from architecture_only_model import ArchitectureOnlyRingAttractor

def test_aggressive_opto_values():
    """
    Test different optogenetic stimulation strengths to find the threshold
    that disrupts ring attractor dynamics (the "aggressive" values).
    """
    print("="*70)
    print("TESTING AGGRESSIVE OPTOGENETIC STIMULATION VALUES")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model with optimal parameters
    model = ArchitectureOnlyRingAttractor(
        n_exc=400,
        n_inh=100,
        sigma_ee=0.2,
        device=device
    )
    model.g_ee = 1.4
    model.g_ie = 2.0
    model.noise_rate_e = 0.01
    model.g_ei = 1.5
    
    # Test different optogenetic strengths
    opto_strengths = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    results = {}
    
    for strength in opto_strengths:
        print(f"\n--- Testing Optogenetic Strength: {strength} ---")
        
        # Establish stable bump
        model.reset_state()
        initial_direction = np.pi / 2  # 90 degrees
        angle_diff = model.preferred_dirs - initial_direction
        angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
        input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
        
        # Form bump
        for t in range(50):
            model(external_input=input_pattern, steps=1)
        
        # Measure bump before opto
        bump_before = model.get_bump_properties()
        print(f"  - Bump before opto: Peak={bump_before['peak_activity']:.3f}, "
              f"Direction={np.degrees(bump_before['decoded_direction']):.1f}°")
        
        # Apply optogenetic stimulation
        activities_during_opto = []
        for t in range(50):
            model(external_input=None, steps=1, opto_input=strength)
            activities_during_opto.append(model.r_e.cpu().numpy().copy())
        
        # Measure bump during opto
        bump_during = model.get_bump_properties()
        mean_activity_during = np.mean([np.mean(act) for act in activities_during_opto])
        print(f"  - During opto: Peak={bump_during['peak_activity']:.3f}, "
              f"Mean activity={mean_activity_during:.3f}")
        
        # Let it recover
        activities_recovery = []
        for t in range(100):
            model(external_input=None, steps=1, opto_input=0.0)
            activities_recovery.append(model.r_e.cpu().numpy().copy())
        
        # Measure bump after recovery
        bump_after = model.get_bump_properties()
        mean_activity_after = np.mean([np.mean(act) for act in activities_recovery])
        print(f"  - After recovery: Peak={bump_after['peak_activity']:.3f}, "
              f"Mean activity={mean_activity_after:.3f}")
        
        # Calculate disruption metrics
        disruption_ratio = bump_during['peak_activity'] / bump_before['peak_activity']
        recovery_ratio = bump_after['peak_activity'] / bump_before['peak_activity']
        activity_increase = mean_activity_during / (bump_before['total_activity'] / model.n_exc)
        
        print(f"  - Disruption ratio: {disruption_ratio:.3f}")
        print(f"  - Recovery ratio: {recovery_ratio:.3f}")
        print(f"  - Activity increase: {activity_increase:.1f}x")
        
        # Determine if this is "aggressive"
        is_aggressive = (disruption_ratio < 0.5 or activity_increase > 3.0)
        print(f"  - {'AGGRESSIVE' if is_aggressive else 'Moderate'} stimulation")
        
        results[strength] = {
            'disruption_ratio': disruption_ratio,
            'recovery_ratio': recovery_ratio,
            'activity_increase': activity_increase,
            'is_aggressive': is_aggressive,
            'bump_before': bump_before,
            'bump_during': bump_during,
            'bump_after': bump_after
        }
    
    return results

def test_standardized_directional_inputs():
    """
    Test standardized directional input protocols from different directions.
    """
    print("\n" + "="*70)
    print("TESTING STANDARDIZED DIRECTIONAL INPUT PROTOCOLS")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = ArchitectureOnlyRingAttractor(
        n_exc=400,
        n_inh=100,
        sigma_ee=0.2,
        device=device
    )
    model.g_ee = 1.4
    model.g_ie = 2.0
    model.noise_rate_e = 0.01
    model.g_ei = 1.5
    
    # Test directions: 0°, 90°, 180°, 270°
    test_directions = [0, 90, 180, 270]
    results = {}
    
    for direction_deg in test_directions:
        print(f"\n--- Testing Direction: {direction_deg}° ---")
        
        model.reset_state()
        direction_rad = np.radians(direction_deg)
        
        # Create standardized input
        angle_diff = model.preferred_dirs - direction_rad
        angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
        input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
        
        # Apply input and measure response
        activities = []
        for t in range(100):
            model(external_input=input_pattern, steps=1)
            activities.append(model.r_e.cpu().numpy().copy())
            
            if t % 20 == 0:
                props = model.get_bump_properties()
                print(f"  - t={t}: Peak={props['peak_activity']:.3f}, "
                      f"Direction={np.degrees(props['decoded_direction']):.1f}°")
        
        # Final measurement
        final_props = model.get_bump_properties()
        target_error = abs(np.degrees(final_props['decoded_direction']) - direction_deg)
        # Handle circular wraparound
        if target_error > 180:
            target_error = 360 - target_error
            
        print(f"  - Final: Peak={final_props['peak_activity']:.3f}, "
              f"Direction={np.degrees(final_props['decoded_direction']):.1f}°, "
              f"Error={target_error:.1f}°")
        
        results[direction_deg] = {
            'final_direction': np.degrees(final_props['decoded_direction']),
            'target_error': target_error,
            'peak_activity': final_props['peak_activity'],
            'activities': activities
        }
    
    return results

def test_global_vs_directional_stimulation():
    """
    Compare effects of global vs. directional stimulation.
    """
    print("\n" + "="*70)
    print("COMPARING GLOBAL vs. DIRECTIONAL STIMULATION")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = ArchitectureOnlyRingAttractor(
        n_exc=400,
        n_inh=100,
        sigma_ee=0.2,
        device=device
    )
    model.g_ee = 1.4
    model.g_ie = 2.0
    model.noise_rate_e = 0.01
    model.g_ei = 1.5
    
    # Test 1: Global stimulation
    print("\n--- Test 1: Global Optogenetic Stimulation ---")
    model.reset_state()
    
    # Establish bump
    initial_direction = np.pi / 2
    angle_diff = model.preferred_dirs - initial_direction
    angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
    input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
    
    for t in range(50):
        model(external_input=input_pattern, steps=1)
    
    bump_before_global = model.get_bump_properties()
    print(f"  - Bump before global stim: Peak={bump_before_global['peak_activity']:.3f}")
    
    # Apply global stimulation
    global_activities = []
    for t in range(50):
        model(external_input=None, steps=1, opto_input=2.0)  # Strong global input
        global_activities.append(model.r_e.cpu().numpy().copy())
    
    bump_during_global = model.get_bump_properties()
    mean_global = np.mean([np.mean(act) for act in global_activities])
    print(f"  - During global stim: Peak={bump_during_global['peak_activity']:.3f}, "
          f"Mean={mean_global:.3f}")
    
    # Test 2: Directional stimulation
    print("\n--- Test 2: Directional Stimulation ---")
    model.reset_state()
    
    # Establish bump
    for t in range(50):
        model(external_input=input_pattern, steps=1)
    
    bump_before_directional = model.get_bump_properties()
    print(f"  - Bump before directional stim: Peak={bump_before_directional['peak_activity']:.3f}")
    
    # Apply directional stimulation (stronger than normal)
    directional_activities = []
    strong_directional = 2.0 * input_pattern  # 2x stronger than normal
    for t in range(50):
        model(external_input=strong_directional, steps=1)
        directional_activities.append(model.r_e.cpu().numpy().copy())
    
    bump_during_directional = model.get_bump_properties()
    mean_directional = np.mean([np.mean(act) for act in directional_activities])
    print(f"  - During directional stim: Peak={bump_during_directional['peak_activity']:.3f}, "
          f"Mean={mean_directional:.3f}")
    
    # Compare effects
    print(f"\n--- Comparison ---")
    global_disruption = bump_during_global['peak_activity'] / bump_before_global['peak_activity']
    directional_disruption = bump_during_directional['peak_activity'] / bump_before_directional['peak_activity']
    
    print(f"  - Global disruption ratio: {global_disruption:.3f}")
    print(f"  - Directional disruption ratio: {directional_disruption:.3f}")
    print(f"  - Global increases mean activity by: {mean_global/(bump_before_global['total_activity']/model.n_exc):.1f}x")
    print(f"  - Directional increases mean activity by: {mean_directional/(bump_before_directional['total_activity']/model.n_exc):.1f}x")
    
    return {
        'global': {
            'before': bump_before_global,
            'during': bump_during_global,
            'activities': global_activities,
            'disruption_ratio': global_disruption
        },
        'directional': {
            'before': bump_before_directional,
            'during': bump_during_directional,
            'activities': directional_activities,
            'disruption_ratio': directional_disruption
        }
    }

def create_comprehensive_plot(aggressive_results, directional_results, global_vs_directional):
    """
    Create a comprehensive plot showing all the test results.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Comprehensive Optogenetic Stimulation Analysis', fontsize=16, fontweight='bold')
    
    # Plot 1: Aggressive stimulation results
    ax = axes[0, 0]
    strengths = list(aggressive_results.keys())
    disruption_ratios = [aggressive_results[s]['disruption_ratio'] for s in strengths]
    activity_increases = [aggressive_results[s]['activity_increase'] for s in strengths]
    
    ax.plot(strengths, disruption_ratios, 'bo-', linewidth=2, label='Disruption Ratio')
    ax.set_xlabel('Optogenetic Strength')
    ax.set_ylabel('Disruption Ratio')
    ax.set_title('Bump Disruption vs. Stimulation Strength')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Plot 2: Activity increase
    ax = axes[0, 1]
    ax.plot(strengths, activity_increases, 'ro-', linewidth=2, label='Activity Increase')
    ax.axhline(y=3.0, color='red', linestyle='--', alpha=0.7, label='3x Threshold')
    ax.set_xlabel('Optogenetic Strength')
    ax.set_ylabel('Activity Increase (x)')
    ax.set_title('Mean Activity Increase vs. Stimulation Strength')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Plot 3: Directional input accuracy
    ax = axes[0, 2]
    directions = list(directional_results.keys())
    errors = [directional_results[d]['target_error'] for d in directions]
    ax.bar(directions, errors, alpha=0.7, color='green')
    ax.set_xlabel('Target Direction (°)')
    ax.set_ylabel('Directional Error (°)')
    ax.set_title('Directional Input Accuracy')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Global vs Directional comparison
    ax = axes[1, 0]
    comparison_data = ['Global', 'Directional']
    disruption_ratios = [
        global_vs_directional['global']['disruption_ratio'],
        global_vs_directional['directional']['disruption_ratio']
    ]
    bars = ax.bar(comparison_data, disruption_ratios, alpha=0.7, color=['red', 'blue'])
    ax.set_ylabel('Disruption Ratio')
    ax.set_title('Global vs. Directional Stimulation')
    ax.grid(True, alpha=0.3)
    
    # Plot 5: Activity profiles during stimulation
    ax = axes[1, 1]
    # Show activity profile during global stimulation
    global_activity = global_vs_directional['global']['activities'][25]  # Middle of stimulation
    preferred_dirs_deg = np.degrees(torch.linspace(0, 2*np.pi, 400))
    ax.plot(preferred_dirs_deg, global_activity, 'r-', linewidth=2, label='Global Stimulation')
    ax.set_xlabel('Neuron Preferred Direction (°)')
    ax.set_ylabel('Activity')
    ax.set_title('Activity Profile During Stimulation')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 6: Summary statistics
    ax = axes[1, 2]
    ax.axis('off')
    
    # Find most aggressive stimulation
    most_aggressive = max(aggressive_results.keys(), 
                         key=lambda x: aggressive_results[x]['activity_increase'])
    
    summary_text = f"""
    SUMMARY OF FINDINGS:
    
    Most Aggressive Stimulation: {most_aggressive}
    - Activity Increase: {aggressive_results[most_aggressive]['activity_increase']:.1f}x
    - Disruption Ratio: {aggressive_results[most_aggressive]['disruption_ratio']:.3f}
    
    Directional Input Accuracy:
    - Mean Error: {np.mean([d['target_error'] for d in directional_results.values()]):.1f}°
    - Max Error: {max([d['target_error'] for d in directional_results.values()]):.1f}°
    
    Stimulation Comparison:
    - Global Disruption: {global_vs_directional['global']['disruption_ratio']:.3f}
    - Directional Disruption: {global_vs_directional['directional']['disruption_ratio']:.3f}
    """
    
    ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace')
    
    plt.tight_layout()
    plt.savefig('comprehensive_opto_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()

def main():
    """Run all the optogenetic stimulation tests."""
    print("="*70)
    print("COMPREHENSIVE OPTOGENETIC STIMULATION ANALYSIS")
    print("="*70)
    
    # Test 1: Aggressive values
    aggressive_results = test_aggressive_opto_values()
    
    # Test 2: Directional inputs
    directional_results = test_standardized_directional_inputs()
    
    # Test 3: Global vs directional
    global_vs_directional = test_global_vs_directional_stimulation()
    
    # Create comprehensive plot
    print(f"\n--- Creating Comprehensive Analysis Plot ---")
    create_comprehensive_plot(aggressive_results, directional_results, global_vs_directional)
    print("  ...plot saved to 'comprehensive_opto_analysis.png'")
    
    # Summary
    print(f"\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)
    
    # Find the most aggressive stimulation
    most_aggressive = max(aggressive_results.keys(), 
                         key=lambda x: aggressive_results[x]['activity_increase'])
    
    print(f"Most aggressive stimulation: {most_aggressive}")
    print(f"   - Activity increase: {aggressive_results[most_aggressive]['activity_increase']:.1f}x")
    print(f"   - Disruption ratio: {aggressive_results[most_aggressive]['disruption_ratio']:.3f}")
    
    print(f"\nDirectional input accuracy:")
    mean_error = np.mean([d['target_error'] for d in directional_results.values()])
    print(f"   - Mean error: {mean_error:.1f}°")
    
    print(f"\nStimulation comparison:")
    global_disruption = global_vs_directional['global']['disruption_ratio']
    directional_disruption = global_vs_directional['directional']['disruption_ratio']
    print(f"   - Global disruption: {global_disruption:.3f}")
    print(f"   - Directional disruption: {directional_disruption:.3f}")
    
    print("="*70)

if __name__ == '__main__':
    main() 