# Ring Attractor with Optogenetic Modeling

Hey there! This project implements a comprehensive ring attractor neural network model with biologically realistic optogenetic stimulation capabilities. The model demonstrates emergent properties from architecture alone and provides tools for studying how optogenetic stimulation affects neural dynamics.

## Project Overview

### Core Features
- **Architecture-only ring attractor** - Emergent properties without training (pretty cool, right?)
- **Biologically realistic ChR2 optogenetic model** - Probabilistic channel dynamics
- **Comprehensive parameter exploration** - Systematic testing of model parameters
- **Extensive validation suite** - Tests for biological accuracy and emergent properties
- **Professional visualizations** - Clean, publication-ready figures

### Key Innovations
1. **Probabilistic ChR2 implementation** with neuron-specific expression levels
2. **Stochastic channel behavior** using Bernoulli sampling
3. **Realistic temporal dynamics** with activation/deactivation kinetics
4. **Network integration** affecting ring attractor dynamics
5. **Comprehensive validation** against experimental data (we actually checked the literature!)

## File Structure

### Core Models
- `architecture_only_model.py` - Base ring attractor implementation
- `chr2_only_model.py` - ChR2 optogenetic model with probabilistic channels

### Analysis and Testing
- `test_architecture_emergence.py` - Comprehensive test suite for emergent properties
- `parameter_exploration.py` - Systematic parameter space exploration
- `optogenetic_accuracy_analysis.py` - Biological validation of optogenetic model
- `measure_bump_width.py` - Bump width analysis and biological comparison
- `test_aggressive_opto_stimulation.py` - Aggressive stimulation testing
- `simple_opto_visualization.py` - Basic optogenetic visualization
- `visualize_opto_activity_phases.py` - Comprehensive phase analysis

### Documentation
- `probabilistic_chr2_implementation_explanation.md` - Detailed implementation guide
- `citable_papers_summary.md` - Essential papers for citations
- `FINAL_PROJECT_SUMMARY.md` - Project overview and key findings
- `neuron_equations_extracted.md` - Mathematical formulation

### Results and Visualizations
- `*.png` files - Generated visualizations and analysis plots
- `Report.md` and `Final_Report.md` - Detailed project reports

## Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd elisa6
```

2. **Create virtual environment:**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Run the setup script to make sure everything works:**
```bash
python setup_project.py
```

## Quick Start

### Basic Ring Attractor Test
```python
python architecture_only_model.py
```

### Comprehensive Architecture Tests
```python
python test_architecture_emergence.py
```

### Parameter Exploration
```python
python parameter_exploration.py
```

### Optogenetic Analysis
```python
python simple_opto_visualization.py
python visualize_opto_activity_phases.py
```

### Biological Validation
```python
python optogenetic_accuracy_analysis.py
python measure_bump_width.py
```

### Quick Demo
```python
python quick_example.py  # This will give you a nice overview
```

## Key Findings

### Architecture Emergence
1. **Ring attractor properties emerge from architecture alone** - no training needed
2. **Activity bumps form spontaneously** in response to localized input
3. **Bumps persist after input removal** (>300 time steps)
4. **Shows biological-like drift behavior**
5. **Accurate direction encoding** (mean error: ~2.3°)
6. **Robust across different parameter settings**

### Optogenetic Modeling
1. **Biologically realistic ChR2 implementation** with sigmoidal response curves
2. **Stochastic channel behavior** matches experimental data
3. **Realistic temporal dynamics** (τ_on ≈ 0.1 ms, τ_off ≈ 0.2 ms)
4. **Network disruption effects** (bump widening, activity increase)
5. **Recovery dynamics** after stimulation cessation
6. **Quantitative metrics** for experimental comparison

## Model Parameters

### Architecture Parameters
- `n_exc=400, n_inh=100` - Network size
- `sigma_ee=0.2` - E→E connectivity width
- `g_ee=1.4, g_ie=2.0, g_ei=1.5` - Synaptic gains
- `tau_e=20.0, tau_i=10.0` - Time constants

### ChR2 Parameters
- `activation_constant=0.5` mW/mm² - Light intensity for 50% activation
- `max_probability=0.8` - Maximum channel opening probability
- `tau_on=0.1, tau_off=0.2` ms - Activation/deactivation time constants
- `wavelength=470` nm - Blue light sensitivity

## Validation Results

### Biological Accuracy
- **ChR2 response curves** match experimental data (R² = 0.988)
- **Temporal dynamics** match Boyden et al. (2005) measurements
- **Stochastic behavior** realistic channel noise
- **Expression level variability** 20-30% (matches literature)

### Network Effects
- **Bump widening** from 6.0° to 110.6° (18x increase)
- **Activity increase** up to 17.3x network-wide activation
- **Peak disruption** up to 3.191x peak activity increase
- **Recovery** partial recovery (14% of original peak)

## Usage Examples

### Basic Bump Formation
```python
from architecture_only_model import ArchitectureOnlyRingAttractor

model = ArchitectureOnlyRingAttractor(n_exc=400, n_inh=100)
model.reset_state()

# Create directional input
initial_direction = np.pi / 2
angle_diff = model.preferred_dirs - initial_direction
input_pattern = 0.5 * torch.exp(-0.5 * (angle_diff / 0.3)**2)

# Run simulation
for t in range(100):
    model(external_input=input_pattern if t < 20 else None, steps=1)

# Get results
props = model.get_bump_properties()
print(f"Peak activity: {props['peak_activity']:.3f}")
print(f"Direction: {np.degrees(props['decoded_direction']):.1f}°")
```

### Optogenetic Stimulation
```python
from chr2_only_model import ChR2OnlyModel

model = ChR2OnlyModel(n_exc=400, n_inh=100)
model.reset_state()

# Establish baseline
# ... (form bump as above)

# Apply optogenetic stimulation
light_intensity = 2.0  # mW/mm²
for t in range(25):
    model(external_input=None, steps=1, light_intensity=light_intensity)

# Get ChR2 statistics
chr2_stats = model.get_chr2_statistics()
print(f"Mean opening probability: {chr2_stats['mean_opening_probability']:.3f}")
```

## Citation

When using this code, please cite:

1. **Boyden et al. (2005)** - Original ChR2 discovery and characterization
2. **Williams et al. (2013)** - Stochastic channel modeling
3. **Mattis et al. (2012)** - Expression level variability
4. **Ben-Yishai et al. (1995)** - Ring attractor theory

See `citable_papers_summary.md` for complete citation details.

## Contributing

This project is designed to be expandable and reproducible. Here are some cool things you could add:

1. **Additional optogenetic tools** (ArchT, ChRmine, etc.)
2. **More complex network architectures** (multi-layer, hierarchical)
3. **Advanced stimulation protocols** (temporal patterns, spatial targeting)
4. **Integration with experimental data** (calibration, validation)
5. **Real-time simulation** (for closed-loop experiments)

Feel free to experiment and add new features!

## License

This project is for research purposes. Please ensure proper attribution when using or building upon this work. And hey, if you make something cool with this, let me know!