import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    """Simple sigmoid function implementation"""
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # Clip to prevent overflow

class ClassicalPerceptionModel:
    """
    Implementation of the classical conception of perception and action.
    
    This model represents the linear chain:
    Stimulus (?) ? f(??s) ? Sensation (s) ? f(s?r) ? Response (r)
    """
    
    def __init__(self):
        # Parameters for stimulus-to-sensation transformation
        self.stimulus_gain = 2.0
        self.stimulus_threshold = 0.5
        
        # Parameters for sensation-to-response transformation  
        self.response_gain = 1.5
        self.response_threshold = 0.3
    
    def stimulus_to_sensation(self, stimulus):
        """
        Transform stimulus ? to sensation s using sigmoid function.
        f(??s): Non-linear transformation representing sensory processing
        """
        return sigmoid(self.stimulus_gain * (stimulus - self.stimulus_threshold))
    
    def sensation_to_response(self, sensation):
        """
        Transform sensation s to response r using sigmoid function.
        f(s?r): Non-linear transformation representing motor control
        """
        return sigmoid(self.response_gain * (sensation - self.response_threshold))
    
    def full_processing_chain(self, stimulus):
        """Complete processing: stimulus ? sensation ? response"""
        sensation = self.stimulus_to_sensation(stimulus)
        response = self.sensation_to_response(sensation)
        return sensation, response
    
    def visualize_model(self):
        """Create visualization matching the classical conception diagram"""
        
        # Create stimulus range
        stimulus_range = np.linspace(0, 2, 100)
        
        # Calculate transformations
        sensations = self.stimulus_to_sensation(stimulus_range)
        responses = self.sensation_to_response(sensations)
        
        # Create figure with subplots
        fig = plt.figure(figsize=(15, 10))
        
        # Main flow diagram (left side)
        ax1 = plt.subplot(2, 3, (1, 4))
        ax1.set_xlim(0, 1)
        ax1.set_ylim(0, 1)
        ax1.axis('off')
        
        # Draw the flow diagram elements
        # Stimulus circle
        circle1 = plt.Circle((0.5, 0.8), 0.08, color='gray', alpha=0.7)
        ax1.add_patch(circle1)
        ax1.text(0.5, 0.8, '?', ha='center', va='center', fontsize=16, fontweight='bold')
        ax1.text(0.1, 0.8, 'Sensory stimulus\nCause', ha='left', va='center', fontsize=10)
        
        # Arrow 1 and function label
        ax1.arrow(0.5, 0.7, 0, -0.15, head_width=0.03, head_length=0.02, fc='black', ec='black')
        ax1.text(0.7, 0.62, r'$f_{\pi \rightarrow s}$', fontsize=12, ha='center')
        
        # Sensation circle
        circle2 = plt.Circle((0.5, 0.5), 0.08, color='gray', alpha=0.7)
        ax1.add_patch(circle2)
        ax1.text(0.5, 0.5, 's', ha='center', va='center', fontsize=16, fontweight='bold')
        ax1.text(0.1, 0.5, 'Sensation', ha='left', va='center', fontsize=10)
        
        # Arrow 2 and function label
        ax1.arrow(0.5, 0.4, 0, -0.15, head_width=0.03, head_length=0.02, fc='black', ec='black')
        ax1.text(0.7, 0.32, r'$f_{s \rightarrow r}$', fontsize=12, ha='center')
        
        # Response circle
        circle3 = plt.Circle((0.5, 0.2), 0.08, color='gray', alpha=0.7)
        ax1.add_patch(circle3)
        ax1.text(0.5, 0.2, 'r', ha='center', va='center', fontsize=16, fontweight='bold')
        ax1.text(0.1, 0.2, 'Behavioral\nresponse', ha='left', va='center', fontsize=10)
        
        # Dependency relationship text
        ax1.text(0.85, 0.65, 'Dependency relationship\nbetween external cause and\nsensory perception', 
                ha='left', va='center', fontsize=9, style='italic')
        ax1.text(0.85, 0.35, 'Dependency relationship\nbetween sensation and\nbehavioral response', 
                ha='left', va='center', fontsize=9, style='italic')
        
        # Stimulus to Sensation plot (top right)
        ax2 = plt.subplot(2, 3, 2)
        ax2.plot(stimulus_range, sensations, 'b-', linewidth=2)
        ax2.set_xlabel('? (Stimulus)', fontsize=12)
        ax2.set_ylabel('s (Sensation)', fontsize=12)
        ax2.set_title('Stimulus ? Sensation\nTransformation', fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, 2)
        ax2.set_ylim(0, 1)
        
        # Sensation to Response plot (bottom right)
        ax3 = plt.subplot(2, 3, 5)
        ax3.plot(sensations, responses, 'r-', linewidth=2)
        ax3.set_xlabel('s (Sensation)', fontsize=12)
        ax3.set_ylabel('r (Response)', fontsize=12)
        ax3.set_title('Sensation ? Response\nTransformation', fontsize=11)
        ax3.grid(True, alpha=0.3)
        ax3.set_xlim(0, 1)
        ax3.set_ylim(0, 1)
        
        # Complete processing chain (far right)
        ax4 = plt.subplot(2, 3, (3, 6))
        ax4.plot(stimulus_range, responses, 'g-', linewidth=2, label='Complete Chain: ? ? s ? r')
        ax4.plot(stimulus_range, sensations, 'b--', linewidth=1, alpha=0.7, label='Intermediate: ? ? s')
        ax4.set_xlabel('? (Stimulus)', fontsize=12)
        ax4.set_ylabel('Output', fontsize=12)
        ax4.set_title('Complete Processing Chain', fontsize=11)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.set_xlim(0, 2)
        ax4.set_ylim(0, 1)
        
        plt.suptitle('Classical Conception of Perception and Action', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def demonstrate_processing(self, sample_stimuli):
        """Demonstrate processing for specific stimulus values"""
        print("Classical Perception Model - Processing Examples")
        print("=" * 50)
        print(f"{'Stimulus (?)':<12} {'Sensation (s)':<15} {'Response (r)':<12}")
        print("-" * 40)
        
        for stimulus in sample_stimuli:
            sensation, response = self.full_processing_chain(stimulus)
            print(f"{stimulus:<12.2f} {sensation:<15.3f} {response:<12.3f}")

def plot_data(x, y=None, kind="line"):
    """Enhanced plotting function following workspace rules"""
    y = y or x
    plt.figure(figsize=(8, 5))
    if kind == "line":
        plt.plot(x, y, marker='o', linewidth=2)
    elif kind == "bar":
        plt.bar(range(len(y)), y)
    elif kind == "scatter":
        plt.scatter(x, y, alpha=0.7)
    plt.title("Data Visualization")
    plt.xlabel("X Values")
    plt.ylabel("Y Values")
    plt.grid(True, alpha=0.3)
    plt.show()

# Example usage and demonstration
if __name__ == "__main__":
    # Create model instance
    model = ClassicalPerceptionModel()
    
    # Visualize the complete model
    model.visualize_model()
    
    # Demonstrate processing with sample stimuli
    sample_stimuli = [0.0, 0.2, 0.5, 0.8, 1.0, 1.5, 2.0]
    model.demonstrate_processing(sample_stimuli)
    
    # Additional analysis: Show sensitivity analysis
    print("\nSensitivity Analysis:")
    print("How small changes in stimulus affect the final response")
    
    base_stimulus = 0.5
    perturbations = [-0.1, -0.05, 0.0, 0.05, 0.1]
    
    print(f"{'Perturbation':<12} {'Final Response':<15} {'Change':<10}")
    print("-" * 37)
    
    base_response = model.full_processing_chain(base_stimulus)[1]
    for pert in perturbations:
        stimulus = base_stimulus + pert
        response = model.full_processing_chain(stimulus)[1]
        change = response - base_response
        print(f"{pert:<12.2f} {response:<15.3f} {change:<10.3f}") 