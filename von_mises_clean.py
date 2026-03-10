import numpy as np
import matplotlib.pyplot as plt
from scipy.special import i0

def von_mises_pdf(theta, mu, kappa):
    """Von Mises probability density function"""
    return np.exp(kappa * np.cos(theta - mu)) / (2 * np.pi * i0(kappa))

def demonstrate_von_mises_as_priors():
    """Show how von Mises distributions represent different prior beliefs"""
    
    # Create angle range
    theta = np.linspace(-np.pi, np.pi, 1000)
    theta_deg = np.rad2deg(theta)
    
    # Different concentration parameters (kappa values)
    kappa_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    colors = ['red', 'orange', 'green', 'blue', 'purple', 'cyan']
    
    plt.figure(figsize=(12, 8))
    
    # Plot different von Mises distributions
    for i, kappa in enumerate(kappa_values):
        # Prior centered at 0 degrees (vertical)
        mu = 0  # Mean direction = 0 (vertical)
        
        # Calculate PDF
        pdf = von_mises_pdf(theta, mu, kappa)
        
        # Plot
        strength = "strong" if kappa > 2 else "weak" if kappa < 1 else "moderate"
        plt.plot(theta_deg, pdf, color=colors[i], linewidth=2, 
                label=f'kappa = {kappa} ({strength} prior)')
    
    plt.xlabel('Angle (degrees)', fontsize=12)
    plt.ylabel('Probability Density', fontsize=12)
    plt.title('Von Mises Distributions as Prior Beliefs About Verticality', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axvline(x=0, color='black', linestyle='--', alpha=0.5, label='True Vertical (0 deg)')
    plt.axvline(x=180, color='black', linestyle='--', alpha=0.5, label='Inverted (180 deg)')
    plt.axvline(x=-180, color='black', linestyle='--', alpha=0.5)
    
    # Add annotations
    plt.annotate('Weak Prior\n(kappa ~ 0)', xy=(-150, 0.05), xytext=(-120, 0.15),
                arrowprops=dict(arrowstyle='->', color='red', alpha=0.7),
                fontsize=10, ha='center')
    
    plt.annotate('Strong Prior\n(kappa > 5)', xy=(0, 1.5), xytext=(60, 1.2),
                arrowprops=dict(arrowstyle='->', color='cyan', alpha=0.7),
                fontsize=10, ha='center')
    
    plt.tight_layout()
    plt.show()
    
    # Explain what each curve means
    print("Von Mises Distribution as Prior Beliefs:")
    print("=" * 50)
    print()
    for i, kappa in enumerate(kappa_values):
        if kappa < 1:
            strength = "WEAK"
            meaning = "Almost no prior belief - nearly uniform"
        elif kappa < 2:
            strength = "MODERATE"
            meaning = "Some prior belief about verticality"
        else:
            strength = "STRONG"
            meaning = "Strong prior belief things are vertical"
        
        print(f"kappa = {kappa:4.1f}: {strength:8} prior - {meaning}")
    
    print("\nKey Insights:")
    print("=" * 20)
    print("- Higher kappa = stronger prior belief about verticality")
    print("- Lower kappa = weaker prior belief (more uniform)")
    print("- kappa = 0 would be completely uniform (no prior bias)")
    print("- All curves are centered at 0 deg (vertical prior)")
    print("- The estimation bias depends on the kappa value!")

def show_how_kappa_affects_bias():
    """Demonstrate how different kappa values create different bias patterns"""
    
    print("\nHow Kappa Affects Estimation Bias:")
    print("=" * 35)
    print()
    print("kappa = 0.1 (Weak Prior):")
    print("  -> Minimal bias, estimates close to true stimulus")
    print("  -> Brain doesn't assume much about verticality")
    print()
    print("kappa = 2.0 (Moderate Prior):")
    print("  -> Moderate bias toward vertical")
    print("  -> Small angles underestimated, large angles overestimated")
    print()
    print("kappa = 10.0 (Strong Prior):")
    print("  -> Strong bias toward vertical")
    print("  -> Everything looks more vertical than it really is")
    print()
    print("This explains individual differences in perception!")
    print("People with stronger priors show more bias.")

if __name__ == "__main__":
    demonstrate_von_mises_as_priors()
    show_how_kappa_affects_bias() 