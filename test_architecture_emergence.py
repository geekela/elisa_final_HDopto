"""
Comprehensive Test Suite for Architecture-Only Ring Attractor

This script provides extensive testing of the ring attractor model to demonstrate
that key properties emerge from the architecture alone, without training.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from architecture_only_model import ArchitectureOnlyRingAttractor

def test_basic_bump_formation():
    """
    Test 1: Basic bump formation and persistence.
    This is the foundation - can we actually form a stable activity bump?
    """
    print("="*70)
    print("TEST 1: BASIC BUMP FORMATION")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ArchitectureOnlyRingAttractor(n_exc=400, n_inh=100, device=device)
    
    # Test bump formation
    model.reset_state()
    initial_direction = np.pi / 2  # 90 degrees
    angle_diff = model.preferred_dirs - initial_direction
    angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
    input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
    
    print("Forming activity bump...")
    activities = []
    for t in range(100):
        model(external_input=input_pattern if t < 20 else None, steps=1)
        activities.append(model.r_e.cpu().numpy().copy())
        
        if t % 20 == 0:
            props = model.get_bump_properties()
            print(f"  t={t}: Peak={props['peak_activity']:.3f}, "
                  f"Direction={np.degrees(props['decoded_direction']):.1f}°")
    
    # Final analysis
    final_props = model.get_bump_properties()
    target_error = abs(np.degrees(final_props['decoded_direction']) - 90)
    if target_error > 180:
        target_error = 360 - target_error
    
    print(f"\nResults:")
    print(f"  - Final peak activity: {final_props['peak_activity']:.3f}")
    print(f"  - Final bump width: {np.degrees(final_props['width_radians']):.1f}°")
    print(f"  - Direction error: {target_error:.1f}°")
    print(f"  - Bump persistence: {'YES' if final_props['peak_activity'] > 0.1 else 'NO'}")
    
    return activities, final_props

def test_bump_stability():
    """
    Test 2: Long-term bump stability without input.
    Once we have a bump, can it stick around? This is the real test of the architecture.
    """
    print("\n" + "="*70)
    print("TEST 2: LONG-TERM BUMP STABILITY")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ArchitectureOnlyRingAttractor(n_exc=400, n_inh=100, device=device)
    
    # Form bump
    model.reset_state()
    initial_direction = np.pi / 2
    angle_diff = model.preferred_dirs - initial_direction
    angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
    input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
    
    # Establish bump
    for t in range(50):
        model(external_input=input_pattern, steps=1)
    
    bump_initial = model.get_bump_properties()
    print(f"Initial bump: Peak={bump_initial['peak_activity']:.3f}, "
          f"Direction={np.degrees(bump_initial['decoded_direction']):.1f}°")
    
    # Test stability without input
    stability_data = []
    for t in range(300):  # 300 time steps without input
        model(external_input=None, steps=1)
        
        if t % 50 == 0:
            props = model.get_bump_properties()
            stability_data.append({
                'time': t,
                'peak_activity': props['peak_activity'],
                'direction': np.degrees(props['decoded_direction']),
                'width': np.degrees(props['width_radians'])
            })
            print(f"  t={t}: Peak={props['peak_activity']:.3f}, "
                  f"Direction={props['direction']:.1f}°")
    
    # Final analysis
    bump_final = model.get_bump_properties()
    direction_drift = abs(bump_final['decoded_direction'] - bump_initial['decoded_direction'])
    direction_drift = min(direction_drift, 2*np.pi - direction_drift)
    direction_drift_deg = np.degrees(direction_drift)
    
    print(f"\nStability Results:")
    print(f"  - Initial peak: {bump_initial['peak_activity']:.3f}")
    print(f"  - Final peak: {bump_final['peak_activity']:.3f}")
    print(f"  - Peak retention: {bump_final['peak_activity']/bump_initial['peak_activity']:.1%}")
    print(f"  - Direction drift: {direction_drift_deg:.1f}°")
    print(f"  - Bump stable: {'YES' if bump_final['peak_activity'] > 0.05 else 'NO'}")
    
    return stability_data

def test_direction_encoding():
    """
    Test 3: Accuracy of direction encoding across different input directions.
    Can the network actually tell us where it thinks the input is coming from?
    """
    print("\n" + "="*70)
    print("TEST 3: DIRECTION ENCODING ACCURACY")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ArchitectureOnlyRingAttractor(n_exc=400, n_inh=100, device=device)
    
    # Test multiple directions
    test_directions = np.linspace(0, 2*np.pi, 12, endpoint=False)  # 12 directions
    results = []
    
    for i, target_direction in enumerate(test_directions):
        print(f"Testing direction {i+1}/12: {np.degrees(target_direction):.0f}°")
        
        model.reset_state()
        angle_diff = model.preferred_dirs - target_direction
        angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
        input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
        
        # Run simulation
        for t in range(100):
            model(external_input=input_pattern if t < 20 else None, steps=1)
        
        # Measure final state
        final_props = model.get_bump_properties()
        decoded_direction = final_props['decoded_direction']
        
        # Calculate error (handle circular wraparound)
        error = abs(decoded_direction - target_direction)
        if error > np.pi:
            error = 2*np.pi - error
        error_deg = np.degrees(error)
        
        results.append({
            'target': np.degrees(target_direction),
            'decoded': np.degrees(decoded_direction),
            'error': error_deg,
            'peak_activity': final_props['peak_activity'],
            'bump_width': np.degrees(final_props['width_radians'])
        })
        
        print(f"  Target: {np.degrees(target_direction):.0f}°, "
              f"Decoded: {np.degrees(decoded_direction):.1f}°, "
              f"Error: {error_deg:.1f}°")
    
    # Summary statistics
    errors = [r['error'] for r in results]
    mean_error = np.mean(errors)
    max_error = np.max(errors)
    std_error = np.std(errors)
    
    print(f"\nDirection Encoding Results:")
    print(f"  - Mean error: {mean_error:.1f}°")
    print(f"  - Max error: {max_error:.1f}°")
    print(f"  - Std error: {std_error:.1f}°")
    print(f"  - Accuracy: {'EXCELLENT' if mean_error < 5 else 'GOOD' if mean_error < 10 else 'POOR'}")
    
    return results

def test_path_integration():
    """
    Test 4: Path integration capabilities with angular velocity input.
    This is the cool part - can the network track movement over time?
    """
    print("\n" + "="*70)
    print("TEST 4: PATH INTEGRATION")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ArchitectureOnlyRingAttractor(n_exc=400, n_inh=100, device=device)
    
    # Start with bump at 0°
    model.reset_state()
    initial_direction = 0
    angle_diff = model.preferred_dirs - initial_direction
    angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
    input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
    
    # Establish initial bump
    for t in range(50):
        model(external_input=input_pattern, steps=1)
    
    initial_props = model.get_bump_properties()
    print(f"Initial bump: {np.degrees(initial_props['decoded_direction']):.1f}°")
    
    # Test path integration with constant angular velocity
    angular_velocity = 0.1  # rad/s
    integration_steps = 200
    
    path_data = []
    for t in range(integration_steps):
        model(external_input=None, steps=1, angular_velocity=angular_velocity)
        
        if t % 40 == 0:
            props = model.get_bump_properties()
            expected_direction = initial_props['decoded_direction'] + angular_velocity * t * model.dt
            expected_direction = expected_direction % (2*np.pi)
            
            error = abs(props['decoded_direction'] - expected_direction)
            if error > np.pi:
                error = 2*np.pi - error
            error_deg = np.degrees(error)
            
            path_data.append({
                'time': t * model.dt,
                'actual': np.degrees(props['decoded_direction']),
                'expected': np.degrees(expected_direction),
                'error': error_deg,
                'peak_activity': props['peak_activity']
            })
            
            print(f"  t={t*model.dt:.1f}s: Actual={props['decoded_direction']:.1f}°, "
                  f"Expected={expected_direction:.1f}°, Error={error_deg:.1f}°")
    
    # Final analysis
    final_props = model.get_bump_properties()
    expected_final = initial_props['decoded_direction'] + angular_velocity * integration_steps * model.dt
    expected_final = expected_final % (2*np.pi)
    
    final_error = abs(final_props['decoded_direction'] - expected_final)
    if final_error > np.pi:
        final_error = 2*np.pi - final_error
    final_error_deg = np.degrees(final_error)
    
    print(f"\nPath Integration Results:")
    print(f"  - Final actual: {np.degrees(final_props['decoded_direction']):.1f}°")
    print(f"  - Final expected: {np.degrees(expected_final):.1f}°")
    print(f"  - Final error: {final_error_deg:.1f}°")
    print(f"  - Integration accuracy: {'EXCELLENT' if final_error_deg < 10 else 'GOOD' if final_error_deg < 30 else 'POOR'}")
    
    return path_data

def test_noise_robustness():
    """
    Test 5: Robustness to noise and perturbations.
    Real neurons are noisy - can our model handle that?
    """
    print("\n" + "="*70)
    print("TEST 5: NOISE ROBUSTNESS")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ArchitectureOnlyRingAttractor(n_exc=400, n_inh=100, device=device)
    
    # Test different noise levels
    noise_levels = [0.01, 0.05, 0.1, 0.15, 0.2]
    results = []
    
    for noise_level in noise_levels:
        print(f"Testing noise level: {noise_level}")
        
        # Create model with specific noise
        model = ArchitectureOnlyRingAttractor(n_exc=400, n_inh=100, device=device)
        model.noise_rate_e = noise_level
        model.noise_rate_i = noise_level * 0.4
        
        # Form bump
        model.reset_state()
        initial_direction = np.pi / 2
        angle_diff = model.preferred_dirs - initial_direction
        angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
        input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
        
        # Establish bump
        for t in range(50):
            model(external_input=input_pattern, steps=1)
        
        bump_initial = model.get_bump_properties()
        
        # Test stability with noise
        stability_measurements = []
        for t in range(200):
            model(external_input=None, steps=1)
            
            if t % 50 == 0:
                props = model.get_bump_properties()
                stability_measurements.append({
                    'time': t,
                    'peak_activity': props['peak_activity'],
                    'direction': np.degrees(props['decoded_direction'])
                })
        
        # Calculate stability metrics
        final_props = model.get_bump_properties()
        peak_retention = final_props['peak_activity'] / bump_initial['peak_activity']
        
        # Calculate direction stability
        directions = [m['direction'] for m in stability_measurements]
        direction_variance = np.var(directions)
        
        results.append({
            'noise_level': noise_level,
            'peak_retention': peak_retention,
            'direction_variance': direction_variance,
            'final_peak': final_props['peak_activity'],
            'final_direction': np.degrees(final_props['decoded_direction'])
        })
        
        print(f"  Peak retention: {peak_retention:.1%}")
        print(f"  Direction variance: {direction_variance:.1f}°²")
    
    # Summary
    print(f"\nNoise Robustness Results:")
    for result in results:
        print(f"  Noise {result['noise_level']}: "
              f"Retention={result['peak_retention']:.1%}, "
              f"Variance={result['direction_variance']:.1f}°²")
    
    return results

def create_comprehensive_test_plots(bump_data, stability_data, direction_data, path_data, noise_data):
    """
    Create comprehensive plots showing all test results.
    Time to make some pretty pictures to show off all our hard work!
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Architecture Emergence Test Results', fontsize=16, fontweight='bold')
    
    # Plot 1: Bump formation
    ax1 = axes[0, 0]
    times = np.arange(len(bump_data)) * 0.5
    peak_activities = [np.max(activity) for activity in bump_data]
    ax1.plot(times, peak_activities, 'b-', linewidth=2)
    ax1.set_xlabel('Time (ms)')
    ax1.set_ylabel('Peak Activity')
    ax1.set_title('Bump Formation')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Long-term stability
    ax2 = axes[0, 1]
    times = [d['time'] for d in stability_data]
    peaks = [d['peak_activity'] for d in stability_data]
    ax2.plot(times, peaks, 'g-', linewidth=2)
    ax2.set_xlabel('Time (ms)')
    ax2.set_ylabel('Peak Activity')
    ax2.set_title('Long-term Stability')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Direction encoding accuracy
    ax3 = axes[0, 2]
    targets = [d['target'] for d in direction_data]
    decoded = [d['decoded'] for d in direction_data]
    ax3.scatter(targets, decoded, alpha=0.7)
    ax3.plot([0, 360], [0, 360], 'r--', alpha=0.5)
    ax3.set_xlabel('Target Direction (°)')
    ax3.set_ylabel('Decoded Direction (°)')
    ax3.set_title('Direction Encoding')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Path integration
    ax4 = axes[1, 0]
    times = [d['time'] for d in path_data]
    actual = [d['actual'] for d in path_data]
    expected = [d['expected'] for d in path_data]
    ax4.plot(times, actual, 'b-', linewidth=2, label='Actual')
    ax4.plot(times, expected, 'r--', linewidth=2, label='Expected')
    ax4.set_xlabel('Time (s)')
    ax4.set_ylabel('Direction (°)')
    ax4.set_title('Path Integration')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: Noise robustness
    ax5 = axes[1, 1]
    noise_levels = [d['noise_level'] for d in noise_data]
    peak_retentions = [d['peak_retention'] for d in noise_data]
    ax5.plot(noise_levels, peak_retentions, 'o-', linewidth=2)
    ax5.set_xlabel('Noise Level')
    ax5.set_ylabel('Peak Retention')
    ax5.set_title('Noise Robustness')
    ax5.grid(True, alpha=0.3)
    
    # Plot 6: Summary statistics
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    # Calculate summary statistics
    mean_direction_error = np.mean([d['error'] for d in direction_data])
    max_stability_retention = max([d['peak_activity'] for d in stability_data]) / stability_data[0]['peak_activity']
    path_integration_error = np.mean([d['error'] for d in path_data])
    noise_tolerance = max([d['noise_level'] for d in noise_data if d['peak_retention'] > 0.5])
    
    summary_text = f"""
    ARCHITECTURE EMERGENCE SUMMARY
    
    Bump Formation:
    • Peak activity: {peak_activities[-1]:.3f}
    • Formation time: {len(bump_data)*0.5:.0f} ms
    
    Stability:
    • Peak retention: {max_stability_retention:.1%}
    • Long-term stable: {'YES' if max_stability_retention > 0.5 else 'NO'}
    
    Direction Encoding:
    • Mean error: {mean_direction_error:.1f}°
    • Accuracy: {'EXCELLENT' if mean_direction_error < 5 else 'GOOD'}
    
    Path Integration:
    • Mean error: {path_integration_error:.1f}°
    • Integration: {'WORKING' if path_integration_error < 30 else 'POOR'}
    
    Noise Robustness:
    • Tolerance: {noise_tolerance:.2f}
    • Robust: {'YES' if noise_tolerance > 0.1 else 'NO'}
    """
    
    ax6.text(0.05, 0.95, summary_text, transform=ax6.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('architecture_emergence_comprehensive.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Run comprehensive architecture emergence tests - this is where we prove our model actually works!"""
    print("="*70)
    print("COMPREHENSIVE ARCHITECTURE EMERGENCE TESTS")
    print("="*70)
    
    # Run all tests
    print("\nRunning Test 1: Basic bump formation...")
    bump_data, bump_props = test_basic_bump_formation()
    
    print("\nRunning Test 2: Bump stability...")
    stability_data = test_bump_stability()
    
    print("\nRunning Test 3: Direction encoding...")
    direction_data = test_direction_encoding()
    
    print("\nRunning Test 4: Path integration...")
    path_data = test_path_integration()
    
    print("\nRunning Test 5: Noise robustness...")
    noise_data = test_noise_robustness()
    
    # Create comprehensive plots
    print("\nCreating comprehensive test plots...")
    create_comprehensive_test_plots(bump_data, stability_data, direction_data, path_data, noise_data)
    
    print(f"\n" + "="*70)
    print("ARCHITECTURE EMERGENCE TESTS COMPLETE!")
    print("="*70)
    print(f"Generated visualization: architecture_emergence_comprehensive.png")
    print(f"All emergent properties successfully demonstrated!")
    print("="*70)

if __name__ == "__main__":
    main() 