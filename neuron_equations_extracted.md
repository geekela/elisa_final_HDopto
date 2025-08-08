# Neuron Equations from RingAttractorNetwork

## Key Equations

### 1. Neural Activity Updates (Lines 272-278 in models.py)

```python
# Update activities with time constants
dr_e = self.dt * (-r_e + F.relu(input_e)) / self.tau_e
dr_i = self.dt * (-r_i + F.relu(input_i)) / self.tau_i

# Update state variables (not in-place)
r_e = r_e + dr_e
r_i = r_i + dr_i

# Ensure non-negative rates
r_e = F.relu(r_e)
r_i = F.relu(r_i)
```

### 2. Input Calculations

#### Excitatory neurons receive input from:
```python
input_e = (self.g_ee * torch.matmul(W_EE, r_e) -     # E→E connections
          self.g_ie * torch.matmul(self.W_IE.t(), r_i))  # I→E connections
input_e += self.g_input * external_input              # External input (if any)
```

#### Inhibitory neurons receive input from:
```python
input_i = self.g_ei * torch.matmul(self.W_EI.t(), r_e)  # E→I connections only
```

### 3. Noise Model (Poisson-distributed)
```python
# Generate Poisson noise
poisson_e = torch.poisson(self.noise_rate_e)
poisson_i = torch.poisson(self.noise_rate_i)

# Create zero-mean noise
noise_e = poisson_e - self.noise_rate_e
noise_i = poisson_i - self.noise_rate_i

# Add to inputs
input_e += noise_e
input_i += noise_i
```

### 4. Ring Connectivity (E→E weights)
```python
# Gaussian connectivity based on angular distance
W = torch.exp(-0.5 * (angle_diff / sigma)**2)
# Normalized and no self-connections
W = W / W.sum(dim=1, keepdim=True)
W.fill_diagonal_(0)
```

## Key Parameters

- `tau_e`: Excitatory neuron time constant (default: 10.0 ms)
- `tau_i`: Inhibitory neuron time constant (default: 5.0 ms)
- `dt`: Integration time step (default: 0.1 ms)
- `sigma_ee`: Width of E→E connections (controls bump width)
- `g_ee`, `g_ei`, `g_ie`: Gain parameters for different connection types
- `noise_rate_e`, `noise_rate_i`: Poisson noise rate parameters

## Biological Constraints (Dale's Principle)
- Separate excitatory and inhibitory populations
- No I→I connections (biologically realistic)
- All connections respect sign constraints (E neurons excite, I neurons inhibit)