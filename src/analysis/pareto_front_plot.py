"""Generate 3D Pareto front visualization."""

import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from sae.generation_manager import Individual, GenerationManager
from entity.configuration_set import KEYS
from entity.configuration_set_aws import ConfigurationSetAWS


def load_pareto_front_from_csv(csv_path: Path | str) -> pd.DataFrame:
    """Load Pareto front from CSV file."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path).rename(columns={"accuracy1": "accuracy", "runtime1": "runtime", "cost1": "cost"})
    return df


def plot_pareto_front_3d(
    df: pd.DataFrame,
    output_path: Path | str = None,
    title: str = "3D Pareto Front",
    figsize: tuple = (12, 9),
    show: bool = True,
) -> None:
    """Create a 3D scatter plot of the Pareto front.
    
    Args:
        df: DataFrame with columns 'accuracy', 'runtime', 'cost'
        output_path: Path to save the figure (optional)
        title: Plot title
        figsize: Figure size (width, height)
        show: Whether to display the plot
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    
    # Extract objectives
    accuracies = df['accuracy'].values
    runtimes = df['runtime'].values
    costs = df['cost'].values
    
    # Create scatter plot
    scatter = ax.scatter(
        accuracies,
        runtimes,
        costs,
        c=accuracies,  # Color by accuracy
        cmap='viridis',
        s=100,
        alpha=0.7,
        edgecolors='black',
        linewidth=0.5
    )
    
    # Labels and title
    ax.set_xlabel('Accuracy', fontsize=11, fontweight='bold')
    ax.set_ylabel('Runtime (s)', fontsize=11, fontweight='bold')
    ax.set_zlabel('Cost ($)', fontsize=11, fontweight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=20)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax, pad=0.1, shrink=0.8)
    cbar.set_label('Accuracy', fontsize=10)
    
    # Improve layout
    ax.grid(True, alpha=0.3)
    ax.view_init(elev=20, azim=45)
    
    plt.tight_layout()
    
    # Save if path provided
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {output_path}")
    
    # Show if requested
    if show:
        plt.show()
    
    plt.close()


def plot_pareto_front_3d_interactive(
    df: pd.DataFrame,
    output_path: Path | str = None,
    title: str = "3D Pareto Front (Interactive)",
) -> None:
    """Create an interactive 3D plot using plotly (if available).
    
    Args:
        df: DataFrame with columns 'accuracy', 'runtime', 'cost'
        output_path: Path to save the HTML file
        title: Plot title
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("Plotly not installed. Install with: pip install plotly")
        return
    
    fig = go.Figure(data=[go.Scatter3d(
        x=df['accuracy'],
        y=df['runtime'],
        z=df['cost'],
        mode='markers',
        marker=dict(
            size=5,
            color=df['accuracy'],
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(title="Accuracy"),
            line=dict(color='black', width=0.5)
        ),
        text=[f"Acc: {a:.4f}<br>Runtime: {r:.2f}s<br>Cost: ${c:.4f}"
              for a, r, c in zip(df['accuracy'], df['runtime'], df['cost'])],
        hoverinfo='text'
    )])
    
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title='Accuracy',
            yaxis_title='Runtime (s)',
            zaxis_title='Cost ($)'
        ),
        width=1000,
        height=800
    )
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(output_path))
        print(f"Interactive plot saved to {output_path}")
    else:
        fig.show()


def plot_pareto_front_2d_projections(
    df: pd.DataFrame,
    output_path: Path | str = None,
    figsize: tuple = (15, 5),
) -> None:
    """Create 2D projection plots of the Pareto front.
    
    Args:
        df: DataFrame with columns 'accuracy', 'runtime', 'cost'
        output_path: Path to save the figure
        figsize: Figure size (width, height)
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Accuracy vs Runtime
    axes[0].scatter(df['accuracy'], df['runtime'], alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
    axes[0].set_xlabel('Accuracy', fontweight='bold')
    axes[0].set_ylabel('Runtime (s)', fontweight='bold')
    axes[0].set_title('Accuracy vs Runtime')
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy vs Cost
    axes[1].scatter(df['accuracy'], df['cost'], alpha=0.6, s=50, edgecolors='black', linewidth=0.5, color='orange')
    axes[1].set_xlabel('Accuracy', fontweight='bold')
    axes[1].set_ylabel('Cost ($)', fontweight='bold')
    axes[1].set_title('Accuracy vs Cost')
    axes[1].grid(True, alpha=0.3)
    
    # Runtime vs Cost
    axes[2].scatter(df['runtime'], df['cost'], alpha=0.6, s=50, edgecolors='black', linewidth=0.5, color='green')
    axes[2].set_xlabel('Runtime (s)', fontweight='bold')
    axes[2].set_ylabel('Cost ($)', fontweight='bold')
    axes[2].set_title('Runtime vs Cost')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"2D projections saved to {output_path}")
    
    plt.show()
    plt.close()


def main():
    """Main entry point: load Pareto front and generate plots."""
    # Configuration
    pareto_front_csv = Path(__file__).resolve().parent.parent.parent / "logs" / "final_results" / "final_pareto_front_r2.csv"
    output_dir = Path(__file__).resolve().parent.parent.parent / "data"
    
    # Check if file exists
    if not pareto_front_csv.exists():
        print(f"Error: Pareto front CSV not found at {pareto_front_csv}")
        print("Please run pareto_front.py first to generate the Pareto front.")
        return
    
    print(f"Loading Pareto front from: {pareto_front_csv}")
    df = load_pareto_front_from_csv(pareto_front_csv)
    print(f"Loaded {len(df)} points on Pareto front")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate 3D plot
    print("\nGenerating 3D plot...")
    plot_3d_path = output_dir / "pareto_front_3d.png"
    plot_pareto_front_3d(df, output_path=plot_3d_path, show=False)
    
    # Generate 2D projections
    print("Generating 2D projection plots...")
    plot_2d_path = output_dir / "pareto_front_2d_projections.png"
    plot_pareto_front_2d_projections(df, output_path=plot_2d_path)
    
    # Try to generate interactive plot
    print("Attempting to generate interactive plot...")
    plot_interactive_path = output_dir / "pareto_front_interactive.html"
    plot_pareto_front_3d_interactive(df, output_path=plot_interactive_path)
    
    # Print statistics
    print("\nPareto Front Statistics:")
    print(f"  Size: {len(df)} individuals")
    print(f"  Accuracy:  min={df['accuracy'].min():.4f}, max={df['accuracy'].max():.4f}, mean={df['accuracy'].mean():.4f}")
    print(f"  Runtime:   min={df['runtime'].min():.2f}s, max={df['runtime'].max():.2f}s, mean={df['runtime'].mean():.2f}s")
    print(f"  Cost:      min=${df['cost'].min():.4f}, max=${df['cost'].max():.4f}, mean=${df['cost'].mean():.4f}")


if __name__ == "__main__":
    main()
