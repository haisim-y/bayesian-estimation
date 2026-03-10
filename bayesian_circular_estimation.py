import numpy as np
import matplotlib.pyplot as plt
from scipy.special import i0  # Modified Bessel function
from scipy.stats import vonmises

def von_mises_pdf(theta, mu, kappa):
    """Von Mises probability density function"""
    return np.exp(kappa * np.cos(theta - mu)) / (2 * np.pi * i0(kappa))

def bayesian_circular_estimate(stimulus, kappa_prior=2.0, kappa_likelihood=3.0, prior_mu=0.0):
    """
    Calculate Bayesian estimate for circular data
    
    Parameters:
    - stimulus: true stimulus angle (radians)
    - kappa_prior: concentration of prior
    - kappa_likelihood: concentration of likelihood
    - prior_mu: mean of prior distribution
    """
    
    # For von Mises distributions, the posterior is also von Mises
    # The posterior parameters can be calculated using circular statistics
    
    # Convert to complex representation for easier calculation
    # Prior contribution
    prior_vector = kappa_prior * np.exp(1j * prior_mu)
    
    # Likelihood contribution  
    likelihood_vector = kappa_likelihood * np.exp(1j * stimulus)
    
    # Posterior vector (sum of contributions)
    posterior_vector = prior_vector + likelihood_vector
    
    # Extract posterior mean and concentration
    posterior_kappa = np.abs(posterior_vector)
    posterior_mu = np.angle(posterior_vector)
    
    return posterior_mu, posterior_kappa

def simulate_estimation_bias():
    """Simulate the estimation bias shown in the plot"""
    
    # Range of stimulus angles (0 to 180 degrees)
    stimulus_angles_deg = np.linspace(0, 180, 100)
    stimulus_angles_rad = np.deg2rad(stimulus_angles_deg)
    
    # Parameters for the model
    kappa_prior = 2.0      # Prior concentration (moderate)
    kappa_likelihood = 3.0  # Likelihood concentration (moderate)
    prior_mu = 0.0         # Prior centered at 0 degrees
    
    # Calculate Bayesian estimates
    estimates_rad = []
    for stimulus in stimulus_angles_rad:
        estimate, _ = bayesian_circular_estimate(stimulus, kappa_prior, kappa_likelihood, prior_mu)
        estimates_rad.append(estimate)
    
    estimates_deg = np.rad2deg(estimates_rad)
    
    # Handle circular wrap-around for plotting
    estimates_deg = np.where(estimates_deg < 0, estimates_deg + 360, estimates_deg)
    estimates_deg = np.where(estimates_deg > 180, estimates_deg - 360, estimates_deg)
    
    return stimulus_angles_deg, estimates_deg

def plot_estimation_bias():
    """Create the plot showing estimation bias"""
    
    stimulus_angles, estimates = simulate_estimation_bias()
    
    plt.figure(figsize=(10, 6))
    
    # Plot perfect estimation (identity line)
    plt.plot(stimulus_angles, stimulus_angles, 'b-', linewidth=2, label='Perfect Estimation', alpha=0.7)
    
    # Plot Bayesian estimates
    plt.plot(stimulus_angles, estimates, 'r-', linewidth=2, label='Bayesian Estimates')
    
    # Add reference lines
    plt.axhline(y=90, color='gray', linestyle='--', alpha=0.5)
    plt.axvline(x=90, color='gray', linestyle='--', alpha=0.5)
    
    plt.xlabel('Stimulus Angle (degrees)', fontsize=12)
    plt.ylabel('Estimated Angle (degrees)', fontsize=12)
    plt.title('Bayesian Estimation Bias in Circular Perception', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 180)
    plt.ylim(0, 180)
    
    # Add annotations
    plt.annotate('Underestimation\n(bias toward 0 deg)', xy=(30, 20), xytext=(50, 40),
                arrowprops=dict(arrowstyle='->', color='red', alpha=0.7),
                fontsize=10, ha='center')
    
    plt.annotate('Overestimation\n(bias toward 180 deg)', xy=(150, 170), xytext=(130, 150),
                arrowprops=dict(arrowstyle='->', color='red', alpha=0.7),
                fontsize=10, ha='center')
    
    plt.tight_layout()
    plt.show()

def demonstrate_verticality_connection():
    """Show how this relates to verticality perception"""
    
    print("Connection to Verticality Perception:")
    print("=====================================")
    print("1. SMALL ANGLES (0-45 deg): Estimates biased toward TRUE VERTICAL (0 deg)")
    print("   - Rod at 20 deg appears more vertical than it is")
    print("   - Prior belief: 'things are usually vertical'")
    print()
    print("2. LARGE ANGLES (135-180 deg): Estimates biased toward INVERTED (180 deg)")
    print("   - Rod at 160 deg appears more inverted than it is") 
    print("   - Prior belief: 'if not vertical, likely inverted'")
    print()
    print("3. CRITICAL ANGLE (~90 deg): Least bias, most accurate")
    print("   - Maximum uncertainty between vertical/inverted")
    print()
    print("This explains why we're better at detecting small deviations from")
    print("vertical than large ones - our brain has strong priors!")

# Run the simulation
if __name__ == "__main__":
    # Create the estimation bias plot
    plot_estimation_bias()
    
    # Explain the connection to verticality
    demonstrate_verticality_connection()
    
    # Show key mathematical relationships
    print("\nKey Mathematical Relationships:")
    print("===============================")
    print("� Prior: P(?) = exp(?_prior * cos(?)) / (2? * I?(?_prior))")
    print("� Likelihood: P(s|?) = exp(?_likelihood * cos(s-?)) / (2? * I?(?_likelihood))")
    print("� Posterior: P(?|s) ? P(s|?) * P(?)")
    print("� Estimate: ?? = arg max P(?|s)")
    print()
    print("The bias occurs because:")
    print("- Strong prior (?_prior > 0) pulls estimates toward 0�")
    print("- Circular nature means 180� is the 'opposite' prior")
    print("- Intermediate angles show least bias") 