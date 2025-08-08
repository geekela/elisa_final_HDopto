"""
ChR2-Only Optogenetic Model

This simplified model focuses exclusively on ChR2 (Channelrhodopsin-2) 
optogenetic stimulation, removing the complexity of multiple tools.
ChR2 is the most widely used excitatory optogenetic tool in neuroscience.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from architecture_only_model import ArchitectureOnlyRingAttractor

class ChR2OnlyModel(ArchitectureOnlyRingAttractor):
    """
    Simplified optogenetic model focusing only on ChR2.
    
    ChR2 Properties:
    - Blue light sensitive (470 nm)
    - Fast activation (τ_on ≈ 0.1 ms)
    - Sigmoidal response curve
    - High conductance when open
    - Most widely used excitatory optogenetic tool
    """
    
    def __init__(self, n_exc=400, n_inh=100, sigma_ee=0.2, device='cpu', **kwargs):
        super().__init__(n_exc=n_exc, n_inh=n_inh, sigma_ee=sigma_ee, device=device, **kwargs)
        
        # ChR2-specific parameters
        self.chr2_properties = {
            'activation_constant': 0.5,  # mW/mm² - light intensity for 50% activation
            'max_probability': 0.8,      # Maximum channel opening probability
            'tau_on': 0.1,              # Activation time constant (ms)
            'tau_off': 0.2,             # Deactivation time constant (ms)
            'wavelength': 470,           # nm - blue light
            'conductance': 1.0           # Relative conductance when open
        }
        
        # Initialize ChR2 channel states
        self.chr2_open_probabilities = torch.zeros(n_exc, device=device)
        self.chr2_states = torch.zeros(n_exc, device=device)
    
    def calculate_chr2_opening_probability(self, light_intensity):
        """
        Calculate ChR2 channel opening probability based on light intensity.
        
        ChR2 follows a sigmoidal response curve:
        P = P_max × (I/I₀) / (1 + I/I₀)
        
        Args:
            light_intensity: Light intensity in mW/mm²
            
        Returns:
            Channel opening probabilities for each neuron
        """
        # Sigmoidal response curve (characteristic of ChR2)
        normalized_intensity = light_intensity / self.chr2_properties['activation_constant']
        base_prob = self.chr2_properties['max_probability'] * (normalized_intensity / (1 + normalized_intensity))
        
        # Add neuron-specific variability (expression levels)
        neuron_specific_prob = base_prob * self.opto_expression_level
        
        # Ensure probabilities are between 0 and 1
        neuron_specific_prob = torch.clamp(neuron_specific_prob, 0, 1)
        
        return neuron_specific_prob
    
    def update_chr2_states(self, light_intensity, dt=None):
        """
        Update ChR2 channel states with realistic temporal dynamics.
        
        Args:
            light_intensity: Current light intensity
            dt: Time step (uses model's dt if None)
        """
        if dt is None:
            dt = self.dt
        
        # Calculate target opening probabilities
        target_probs = self.calculate_chr2_opening_probability(light_intensity)
        
        # Update channel states with temporal dynamics
        if light_intensity > 0:
            # Channel opening dynamics
            d_prob = (target_probs - self.chr2_open_probabilities) / self.chr2_properties['tau_on']
        else:
            # Channel closing dynamics
            d_prob = (0 - self.chr2_open_probabilities) / self.chr2_properties['tau_off']
        
        self.chr2_open_probabilities += d_prob * dt
        self.chr2_open_probabilities = torch.clamp(self.chr2_open_probabilities, 0, 1)
        
        # Update actual channel states (stochastic)
        self.chr2_states = torch.bernoulli(self.chr2_open_probabilities)
    
    def forward(self, external_input=None, steps=1, light_intensity=0.0, angular_velocity=0.0):
        """
        Enhanced forward pass with ChR2-specific optogenetic stimulation.
        
        Args:
            external_input: External directional input
            steps: Number of simulation steps
            light_intensity: Blue light intensity for ChR2 stimulation (mW/mm²)
            angular_velocity: Angular velocity for path integration
        """
        r_e = self.r_e.clone()
        r_i = self.r_i.clone()
        
        for _ in range(steps):
            # Update ChR2 channel states
            self.update_chr2_states(light_intensity)
            
            # Calculate all inputs to the excitatory population
            recurrent_input = self.g_ee * torch.matmul(self.W_EE, r_e)
            rotational_input = self.g_turn * angular_velocity * torch.matmul(self.W_asym, r_e)
            inhibitory_input = self.g_ie * torch.matmul(self.W_IE, r_i)
            
            # Sum the core inputs
            input_e = recurrent_input + rotational_input - inhibitory_input
            
            # External directional input if provided
            if external_input is not None:
                input_e += self.g_input * external_input
            
            # ChR2 optogenetic stimulation
            if light_intensity > 0:
                # ChR2 opening creates cation current (depolarizing)
                # The amount of current depends on the number of open channels
                chr2_current = light_intensity * self.chr2_properties['conductance'] * self.chr2_states.float()
                input_e += chr2_current
            
            # Calculate inputs to the inhibitory population
            input_i = self.g_ei * torch.matmul(self.W_EI, r_e)
            
            # Add Poisson noise
            noise_e = torch.poisson(torch.full_like(input_e, self.noise_rate_e))
            noise_i = torch.poisson(torch.full_like(input_i, self.noise_rate_i))
            
            # Zero-mean noise
            input_e += noise_e - self.noise_rate_e
            input_i += noise_i - self.noise_rate_i
            
            # Update activities
            dr_e = self.dt * (-r_e + torch.relu(input_e)) / self.tau_e
            dr_i = self.dt * (-r_i + torch.relu(input_i)) / self.tau_i
            
            # Update states
            r_e = r_e + dr_e
            r_i = r_i + dr_i
            
            # Ensure non-negative rates
            r_e = torch.relu(r_e)
            r_i = torch.relu(r_i)
        
        # Update internal state
        self.r_e = r_e.detach()
        self.r_i = r_i.detach()
        
        return r_e
    
    def get_chr2_statistics(self):
        """Get statistics about ChR2 channel opening."""
        return {
            'mean_opening_probability': self.chr2_open_probabilities.mean().item(),
            'std_opening_probability': self.chr2_open_probabilities.std().item(),
            'fraction_open_channels': self.chr2_states.float().mean().item(),
            'max_opening_probability': self.chr2_open_probabilities.max().item(),
            'min_opening_probability': self.chr2_open_probabilities.min().item(),
            'light_intensity_threshold': self.chr2_properties['activation_constant'],
            'max_probability': self.chr2_properties['max_probability']
        }

def test_chr2_only_model():
    """
    Test the ChR2-only model with different light intensities.
    """
    print("="*70)
    print("TESTING CHR2-ONLY OPTOGENETIC MODEL")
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
    
    # Test different light intensities
    light_intensities = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0]
    results = {}
    
    for intensity in light_intensities:
        print(f"\n--- Testing ChR2 with Light Intensity: {intensity} mW/mm² ---")
        
        # Reset model
        model.reset_state()
        
        # Establish stable bump
        initial_direction = np.pi / 2
        angle_diff = model.preferred_dirs - initial_direction
        angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
        input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
        
        # Form bump
        for t in range(50):
            model(external_input=input_pattern, steps=1)
        
        bump_before = model.get_bump_properties()
        print(f"  - Bump before ChR2: Peak={bump_before['peak_activity']:.3f}")
        
        # Apply ChR2 stimulation
        activities_during = []
        chr2_stats_during = []
        
        for t in range(50):
            model(external_input=None, steps=1, light_intensity=intensity)
            activities_during.append(model.r_e.cpu().numpy().copy())
            chr2_stats_during.append(model.get_chr2_statistics())
        
        bump_during = model.get_bump_properties()
        mean_chr2_prob = np.mean([stats['mean_opening_probability'] for stats in chr2_stats_during])
        mean_fraction_open = np.mean([stats['fraction_open_channels'] for stats in chr2_stats_during])
        
        print(f"  - ChR2 opening prob: {mean_chr2_prob:.3f}")
        print(f"  - Fraction open channels: {mean_fraction_open:.3f}")
        print(f"  - Bump peak: {bump_during['peak_activity']:.3f}")
        
        # Calculate disruption metrics
        disruption_ratio = bump_during['peak_activity'] / bump_before['peak_activity']
        activity_increase = np.mean([np.mean(act) for act in activities_during]) / (bump_before['total_activity'] / model.n_exc)
        
        print(f"  - Disruption ratio: {disruption_ratio:.3f}")
        print(f"  - Activity increase: {activity_increase:.1f}x")
        
        results[intensity] = {
            'bump_before': bump_before,
            'bump_during': bump_during,
            'mean_chr2_prob': mean_chr2_prob,
            'mean_fraction_open': mean_fraction_open,
            'disruption_ratio': disruption_ratio,
            'activity_increase': activity_increase,
            'activities': activities_during,
            'chr2_stats': chr2_stats_during
        }
    
    return results

def create_chr2_analysis_plot(results):
    """
    Create comprehensive analysis plot for ChR2-only model.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('ChR2-Only Optogenetic Analysis', fontsize=16, fontweight='bold')
    
    # Extract data
    intensities = list(results.keys())
    chr2_probs = [results[i]['mean_chr2_prob'] for i in intensities]
    fractions_open = [results[i]['mean_fraction_open'] for i in intensities]
    disruptions = [results[i]['disruption_ratio'] for i in intensities]
    activity_increases = [results[i]['activity_increase'] for i in intensities]
    
    # Plot 1: ChR2 opening probability vs light intensity
    ax = axes[0, 0]
    ax.plot(intensities, chr2_probs, 'bo-', linewidth=2, markersize=8)
    ax.axhline(y=0.4, color='red', linestyle='--', alpha=0.7, label='50% of Max (0.8)')
    ax.set_xlabel('Light Intensity (mW/mm²)')
    ax.set_ylabel('ChR2 Opening Probability')
    ax.set_title('ChR2 Response Curve (Sigmoidal)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Fraction of open channels
    ax = axes[0, 1]
    ax.plot(intensities, fractions_open, 'go-', linewidth=2, markersize=8)
    ax.set_xlabel('Light Intensity (mW/mm²)')
    ax.set_ylabel('Fraction of Open ChR2 Channels')
    ax.set_title('ChR2 Channel Opening Fraction')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Bump disruption
    ax = axes[1, 0]
    ax.plot(intensities, disruptions, 'ro-', linewidth=2, markersize=8)
    ax.axhline(y=1.0, color='black', linestyle='-', alpha=0.3, label='No Disruption')
    ax.set_xlabel('Light Intensity (mW/mm²)')
    ax.set_ylabel('Bump Disruption Ratio')
    ax.set_title('Network Disruption by ChR2')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Activity increase
    ax = axes[1, 1]
    ax.plot(intensities, activity_increases, 'mo-', linewidth=2, markersize=8)
    ax.axhline(y=1.0, color='black', linestyle='-', alpha=0.3, label='No Increase')
    ax.set_xlabel('Light Intensity (mW/mm²)')
    ax.set_ylabel('Activity Increase (x)')
    ax.set_title('Mean Activity Increase by ChR2')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('chr2_only_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()

def main():
    """Run the ChR2-only model analysis."""
    print("="*70)
    print("CHR2-ONLY OPTOGENETIC MODEL ANALYSIS")
    print("="*70)
    
    # Test ChR2-only model
    results = test_chr2_only_model()
    
    # Create analysis plot
    print(f"\n--- Creating ChR2 Analysis Plot ---")
    create_chr2_analysis_plot(results)
    print("  ...plot saved to 'chr2_only_analysis.png'")
    
    # Summary
    print(f"\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)
    
    # Find threshold for significant activation
    threshold_intensity = None
    for intensity in sorted(results.keys()):
        if results[intensity]['mean_chr2_prob'] > 0.4:  # 50% of max probability
            threshold_intensity = intensity
            break
    
    print(f"ChR2 Analysis Results:")
    print(f"  - Activation threshold: {threshold_intensity} mW/mm²")
    print(f"  - Max opening probability: {results[5.0]['mean_chr2_prob']:.3f}")
    print(f"  - Max disruption ratio: {results[5.0]['disruption_ratio']:.3f}")
    print(f"  - Max activity increase: {results[5.0]['activity_increase']:.1f}x")
    
    print(f"\nChR2 Properties:")
    print(f"  - Wavelength: 470 nm (blue light)")
    print(f"  - Activation constant: 0.5 mW/mm²")
    print(f"  - Max probability: 0.8")
    print(f"  - τ_on: 0.1 ms, τ_off: 0.2 ms")
    
    print("="*70)

if __name__ == '__main__':
    main() 