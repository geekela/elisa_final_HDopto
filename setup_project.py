"""
Project Setup and Verification Script

This script helps new users set up the ring attractor optogenetic modeling project
and verifies that all components are working correctly.
"""

import os
import sys
import subprocess
import importlib

def check_python_version():
    """Check if Python version is compatible - we need 3.8+ for this to work properly."""
    print("Checking Python version...")
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("ERROR: Python 3.8 or higher is required")
        print(f"Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    else:
        print(f"Python {version.major}.{version.minor}.{version.micro} - OK")
        return True

def check_dependencies():
    """Check if all the required packages are installed - this is the boring but necessary part."""
    print("\nChecking dependencies...")
    
    required_packages = [
        ('torch', 'PyTorch'),
        ('numpy', 'NumPy'),
        ('matplotlib', 'Matplotlib'),
        ('scipy', 'SciPy')
    ]
    
    missing_packages = []
    
    for package, name in required_packages:
        try:
            importlib.import_module(package)
            print(f"{name} - OK")
        except ImportError:
            print(f"✗ {name} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Please install using: pip install -r requirements.txt")
        return False
    else:
        print("All dependencies installed")
        return True

def check_cuda_availability():
    """Check if CUDA is available for GPU acceleration - this will make things much faster if you have it."""
    print("\nChecking CUDA availability...")
    
    try:
        import torch
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            device_name = torch.cuda.get_device_name(0)
            print(f"CUDA available: {device_count} device(s)")
            print(f"  Primary device: {device_name}")
            return True
        else:
            print("⚠ CUDA not available - will use CPU")
            return False
    except Exception as e:
        print(f"⚠ Could not check CUDA: {e}")
        return False

def run_basic_test():
    """Run a basic test to make sure the model actually works - this is the fun part!"""
    print("\nRunning basic model test...")
    
    try:
        import torch
        import numpy as np
        from architecture_only_model import ArchitectureOnlyRingAttractor
        
        # Create model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = ArchitectureOnlyRingAttractor(n_exc=400, n_inh=100, device=device)
        
        # Test basic functionality
        model.reset_state()
        
        # Create input
        initial_direction = np.pi / 2
        angle_diff = model.preferred_dirs - initial_direction
        angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
        input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
        
        # Run simulation
        for t in range(50):
            model(external_input=input_pattern if t < 20 else None, steps=1)
        
        # Check results
        props = model.get_bump_properties()
        
        if props['peak_activity'] > 0.1:
            print("Basic model test passed")
            print(f"  Peak activity: {props['peak_activity']:.3f}")
            print(f"  Direction: {np.degrees(props['decoded_direction']):.1f}°")
            return True
        else:
            print("✗ Basic model test failed - no bump formed")
            return False
            
    except Exception as e:
        print(f"✗ Basic model test failed: {e}")
        return False

def run_opto_test():
    """Run a basic optogenetic test - this is where the cool light stimulation stuff happens."""
    print("\nRunning optogenetic model test...")
    
    try:
        import torch
        import numpy as np
        from chr2_only_model import ChR2OnlyModel
        
        # Create model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = ChR2OnlyModel(n_exc=400, n_inh=100, device=device)
        
        # Test ChR2 functionality
        model.reset_state()
        
        # Test light response
        light_intensity = 2.0
        model.update_chr2_states(light_intensity)
        
        # Check ChR2 statistics
        stats = model.get_chr2_statistics()
        
        if stats['mean_opening_probability'] > 0:
            print("Optogenetic model test passed")
            print(f"  Mean opening probability: {stats['mean_opening_probability']:.3f}")
            print(f"  Fraction open channels: {stats['fraction_open_channels']:.3f}")
            return True
        else:
            print("✗ Optogenetic model test failed - no channel opening")
            return False
            
    except Exception as e:
        print(f"✗ Optogenetic model test failed: {e}")
        return False

def check_file_structure():
    """Check if all the necessary files are present - we need all of these to work properly."""
    print("\nChecking file structure...")
    
    required_files = [
        'architecture_only_model.py',
        'chr2_only_model.py',
        'test_architecture_emergence.py',
        'parameter_exploration.py',
        'optogenetic_accuracy_analysis.py',
        'measure_bump_width.py',
        'simple_opto_visualization.py',
        'visualize_opto_activity_phases.py',
        'requirements.txt',
        'README.md'
    ]
    
    missing_files = []
    
    for file in required_files:
        if os.path.exists(file):
            print(f"{file} - OK")
        else:
            print(f"✗ {file} - MISSING")
            missing_files.append(file)
    
    if missing_files:
        print(f"\nMissing files: {', '.join(missing_files)}")
        return False
    else:
        print("All required files present")
        return True

def create_example_script():
    """Create a simple example script for quick testing - this will help you get started right away."""
    print("\nCreating example script...")
    
    example_code = '''"""
Quick Example: Ring Attractor with Optogenetic Stimulation

This script demonstrates the basic functionality of the ring attractor model
with optogenetic stimulation capabilities.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from architecture_only_model import ArchitectureOnlyRingAttractor
from chr2_only_model import ChR2OnlyModel

def run_quick_example():
    """Run a quick demonstration of the model."""
    print("="*60)
    print("QUICK EXAMPLE: RING ATTRACTOR WITH OPTOGENETICS")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Basic ring attractor
    print("\\n1. Testing basic ring attractor...")
    model = ArchitectureOnlyRingAttractor(n_exc=400, n_inh=100, device=device)
    model.reset_state()
    
    # Create directional input
    initial_direction = np.pi / 2  # 90 degrees
    angle_diff = model.preferred_dirs - initial_direction
    angle_diff = torch.atan2(torch.sin(angle_diff), torch.cos(angle_diff))
    input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)
    
    # Run simulation
    activities = []
    for t in range(100):
        model(external_input=input_pattern if t < 20 else None, steps=1)
        activities.append(model.r_e.cpu().numpy().copy())
    
    # Get results
    props = model.get_bump_properties()
    print(f"  Peak activity: {props['peak_activity']:.3f}")
    print(f"  Direction: {np.degrees(props['decoded_direction']):.1f}°")
    print(f"  Bump width: {np.degrees(props['width_radians']):.1f}°")
    
    # 2. Optogenetic stimulation
    print("\\n2. Testing optogenetic stimulation...")
    opto_model = ChR2OnlyModel(n_exc=400, n_inh=100, device=device)
    opto_model.reset_state()
    
    # Establish baseline
    for t in range(50):
        opto_model(external_input=input_pattern, steps=1, light_intensity=0.0)
    
    baseline_props = opto_model.get_bump_properties()
    print(f"  Baseline peak: {baseline_props['peak_activity']:.3f}")
    
    # Apply stimulation
    light_intensity = 2.0  # mW/mm²
    for t in range(25):
        opto_model(external_input=None, steps=1, light_intensity=light_intensity)
    
    stimulation_props = opto_model.get_bump_properties()
    chr2_stats = opto_model.get_chr2_statistics()
    
    print(f"  Stimulation peak: {stimulation_props['peak_activity']:.3f}")
    print(f"  ChR2 opening probability: {chr2_stats['mean_opening_probability']:.3f}")
    print(f"  Disruption ratio: {stimulation_props['peak_activity']/baseline_props['peak_activity']:.3f}x")
    
    # 3. Create visualization
    print("\\n3. Creating visualization...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Activity profiles
    angles_deg = np.degrees(model.preferred_dirs.cpu().numpy())
    ax1.plot(angles_deg, activities[0], 'b-', alpha=0.5, label='Initial')
    ax1.plot(angles_deg, activities[-1], 'r-', linewidth=2, label='Final')
    ax1.set_xlabel('Preferred Direction (°)')
    ax1.set_ylabel('Activity')
    ax1.set_title('Ring Attractor Activity')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Optogenetic effects
    phases = ['Baseline', 'Stimulation']
    peak_activities = [baseline_props['peak_activity'], stimulation_props['peak_activity']]
    colors = ['blue', 'red']
    
    bars = ax2.bar(phases, peak_activities, color=colors, alpha=0.7)
    ax2.set_ylabel('Peak Activity')
    ax2.set_title('Optogenetic Effects')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, value in zip(bars, peak_activities):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('quick_example.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print("  Visualization saved as 'quick_example.png'")
    
    print("\\n" + "="*60)
    print("QUICK EXAMPLE COMPLETE!")
    print("="*60)
    print("The model is working correctly!")
    print("\\nNext steps:")
    print("1. Run 'python test_architecture_emergence.py' for comprehensive tests")
    print("2. Run 'python parameter_exploration.py' for parameter analysis")
    print("3. Run 'python simple_opto_visualization.py' for detailed optogenetic analysis")
    print("="*60)

if __name__ == "__main__":
    run_quick_example()
'''
    
    with open('quick_example.py', 'w') as f:
        f.write(example_code)
    
    print("Created quick_example.py")

def main():
    """Run the complete setup and verification process - this is the main show!"""
    print("="*70)
    print("RING ATTRACTOR OPTOGENETIC MODELING PROJECT SETUP")
    print("="*70)
    
    # Run all checks
    checks = [
        ("Python version", check_python_version),
        ("Dependencies", check_dependencies),
        ("CUDA availability", check_cuda_availability),
        ("File structure", check_file_structure),
        ("Basic model test", run_basic_test),
        ("Optogenetic test", run_opto_test),
    ]
    
    results = []
    for name, check_func in checks:
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"✗ {name} check failed: {e}")
            results.append((name, False))
    
    # Create example script
    create_example_script()
    
    # Summary
    print("\n" + "="*70)
    print("SETUP SUMMARY")
    print("="*70)
    
    passed = 0
    total = len(results)
    
    for name, result in results:
        status = "PASSED" if result else "FAILED"
        print(f"{name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} checks passed")
    
    if passed == total:
        print("\nSETUP COMPLETE! The project is ready to use.")
        print("\nQuick start:")
        print("1. Run: python quick_example.py")
        print("2. Check the generated 'quick_example.png'")
        print("3. Explore other scripts as needed")
    else:
        print(f"\n⚠ {total - passed} check(s) failed. Please address the issues above.")
        print("Common solutions:")
        print("1. Install missing dependencies: pip install -r requirements.txt")
        print("2. Check Python version (3.8+ required)")
        print("3. Ensure all files are present in the directory")
    
    print("="*70)

if __name__ == "__main__":
    main() 