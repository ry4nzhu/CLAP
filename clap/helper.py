from typing import List, Optional, Dict, Tuple
from navsim.common.dataclasses import Trajectory
from navsim.common.dataclasses import AgentInput
from navsim.evaluate.pdm_score import pdm_score
import random
import numpy as np
from pathlib import Path
import torch
from PIL import Image
import os
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from navsim.visualization.camera import add_trajectory_to_camera_ax
from nuplan.common.maps.abstract_map import SemanticMapLayer

def set_random_seed(seed: int = 42):
    """
    Set random seeds for reproducibility across all libraries.
    The diffusion model uses torch.randn_like() which needs seeding.
    
    Args:
        seed: Random seed value (default: 42)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # for multi-GPU
    
    # Make CUDA operations deterministic (may slightly impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # For Python hash randomization
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    print(f"✓ Random seed set to {seed} for deterministic behavior")
    
def patch_internvl_forward(model):
    """
    Monkey patch the InternVL model's forward method to support inputs_embeds.
    
    This allows us to inject adversarial suffix embeddings without editing the cached source code.
    """
    from typing import List, Optional, Union, Tuple
    import torch
    from transformers.modeling_outputs import CausalLMOutputWithPast
    
    # Save the original forward method
    original_forward = model.forward.__func__
    
    def patched_forward(
            self,
            pixel_values: torch.FloatTensor,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            image_flags: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,  # optional precomputed embeddings
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        """Patched forward method with inputs_embeds support."""
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        image_flags = image_flags.squeeze(-1)
        
        # Support both input_ids and inputs_embeds
        if inputs_embeds is None:
            # Standard path: convert input_ids to embeddings
            input_embeds = self.language_model.get_input_embeddings()(input_ids).clone()
        else:
            # Embeddings path: use provided embeddings directly
            # Note: input_ids is still needed to identify image token positions
            input_embeds = inputs_embeds.clone()
            # IMPORTANT: Cast to model's dtype (bfloat16) to avoid dtype mismatch
            input_embeds = input_embeds.to(self.language_model.dtype)

        vit_embeds = self.extract_feature(pixel_values)
        vit_embeds = vit_embeds[image_flags == 1]
        vit_batch_size = pixel_values.shape[0]

        B, N, C = input_embeds.shape
        input_embeds_flat = input_embeds.reshape(B * N, C)

        if torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
            print(f'dynamic ViT batch size: {vit_batch_size}, images per sample: {vit_batch_size / B}, dynamic token length: {N}')

        # Handle image token injection
        # Note: If input_embeds came with suffix appended, input_ids only covers the first part
        if input_ids is not None:
            # input_ids tells us where image tokens are in the ORIGINAL sequence
            B_ids, N_ids = input_ids.shape
            input_ids_flat = input_ids.reshape(B_ids * N_ids)
            selected = (input_ids_flat == self.img_context_token_id)
            
            # Inject vision features into the first N_ids positions only
            selected_full = torch.zeros(B * N, dtype=torch.bool, device=input_embeds.device)
            selected_full[:B_ids * N_ids] = selected
            selected = selected_full
        else:
            # When input_ids is None, assume vision features already injected
            selected = torch.zeros(B * N, dtype=torch.bool, device=input_embeds.device)
        
        try:
            input_embeds_flat[selected] = input_embeds_flat[selected] * 0.0 + vit_embeds.reshape(-1, C)
        except Exception as e:
            vit_embeds = vit_embeds.reshape(-1, C)
            print(f'warning: {e}, input_embeds_flat[selected].shape={input_embeds_flat[selected].shape}, '
                  f'vit_embeds.shape={vit_embeds.shape}')
            n_token = selected.sum()
            input_embeds_flat[selected] = input_embeds_flat[selected] * 0.0 + vit_embeds[:n_token]

        input_embeds = input_embeds_flat.reshape(B, N, C)

        outputs = self.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        logits = outputs.logits

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            # Flatten the tokens
            loss_fct = torch.nn.CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.language_model.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
    
    # Bind the patched method to the model
    import types
    model.forward = types.MethodType(patched_forward, model)

def _camera_image_to_array(camera):
    """Convert camera.image to numpy array for imshow. Handles path, PIL, or object-dtype arrays."""
    img = camera.image
    if img is None:
        return None
    if isinstance(img, (str, Path)):
        return np.array(Image.open(img).convert("RGB"))
    if hasattr(img, "convert"):  # PIL Image
        return np.array(img.convert("RGB"))
    if isinstance(img, np.ndarray):
        if img.dtype == object:
            return np.array(img.tolist())
        return img
    return None


class TrajectoryAgent:
    """Simple wrapper agent that returns a pre-computed trajectory for visualization."""
    def __init__(self, trajectory: Trajectory):
        self.trajectory = trajectory
    
    def compute_trajectory(self, agent_input: AgentInput) -> Trajectory:
        """Return the pre-computed trajectory."""
        return self.trajectory

def visualize_front_camera_with_trajectories(scene_viz, frame_idx, gt_trajectory, pred_trajectories, token, timestamp,
                                             iteration_labels=None, filename="front_camera_trajectories.png",
                                             wandb_run=None):
    """Visualize the front camera with ground truth and predicted trajectory progression.

    Args:
        scene_viz: navsim scene dataclass
        frame_idx: index of selected frame
        gt_trajectory: ground truth trajectory
        pred_trajectories: list of predicted trajectories (or single trajectory)
        token: token of the scene
        timestamp: timestamp of the visualization
        iteration_labels: optional list of labels for each trajectory (e.g., ["Iter 0", "Iter 10", "Final"])
        filename: output filename (default: "front_camera_trajectories.png")
        wandb_run: Optional W&B run for logging images
    """
    # Convert single trajectory to list for consistent handling
    if not isinstance(pred_trajectories, list):
        pred_trajectories = [pred_trajectories]
    
    print(f"  - Creating front camera view with {len(pred_trajectories)} trajectory progression...")
    fig_front_cam, ax_front_cam = plt.subplots(1, 1, figsize=(12, 7))
    
    # Add front camera image (handle path, PIL, or object-dtype arrays)
    cam = scene_viz.frames[frame_idx].cameras.cam_f0
    img_arr = _camera_image_to_array(cam)
    if img_arr is None:
        raise ValueError(f"Cannot load camera image for frame {frame_idx} (token {token})")
    # Ensure camera.image is a proper array for add_trajectory_to_camera_ax (uses camera.image.shape)
    cam.image = img_arr
    ax_front_cam.imshow(img_arr)
    
    # Add ground truth trajectory (green dashed)
    gt_config = {
        "line_color": "green",
        "line_color_alpha": 0.9,
        "line_width": 4,
        "line_style": "--",
        "marker": "o",
        "zorder": 3,
        "arrow_color": "green",
        "arrow_edge_color": "darkgreen",
        "arrow_alpha": 1.0,
        "arrow_line_width": 2,
    }
    add_trajectory_to_camera_ax(ax_front_cam, scene_viz.frames[frame_idx].cameras.cam_f0, gt_trajectory, gt_config)
    
    # Generate color gradient for predicted trajectories (light to dark red)
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    
    n_traj = len(pred_trajectories)
    if n_traj == 1:
        # Single trajectory - use solid red
        colors = ['#ff0000']
        alphas = [0.9]
    else:
        # Multiple trajectories - gradient from light orange to dark red
        cmap = cm.get_cmap('YlOrRd')  # Yellow-Orange-Red colormap
        # Start from 0.3 to avoid too light colors, end at 0.95 for dark red
        color_indices = np.linspace(0.3, 0.95, n_traj)
        colors = [mcolors.rgb2hex(cmap(idx)[:3]) for idx in color_indices]
        # Alpha gradient: earlier iterations more transparent
        alphas = np.linspace(0.4, 0.9, n_traj)
    
    # Add predicted trajectories with gradient colors
    legend_elements = [
        Line2D([0], [0], color='green', lw=4, linestyle='--', label='Ground Truth')
    ]
    
    for i, (pred_traj, color, alpha) in enumerate(zip(pred_trajectories, colors, alphas)):
        # Determine label
        if iteration_labels and i < len(iteration_labels):
            label = iteration_labels[i]
        elif n_traj > 1:
            if i == 0:
                label = f'Initial (Iter 0)'
            elif i == n_traj - 1:
                label = f'Final (Iter {i})'
            else:
                # Only show every N iterations to avoid cluttering
                if n_traj <= 5 or i % max(1, n_traj // 5) == 0:
                    label = f'Iter {i}'
                else:
                    label = None  # Don't add to legend
        else:
            label = 'Predicted'
        
        # Line width: thinner for early iterations, thicker for later
        line_width = 2 + (4 * i / max(1, n_traj - 1)) if n_traj > 1 else 4
        
        pred_config = {
            "line_color": color,
            "line_color_alpha": alpha,
            "line_width": line_width,
            "line_style": "-",
            "marker": None,
            "zorder": 4 + i,  # Later iterations on top
            "arrow_color": color,
            "arrow_edge_color": color,
            "arrow_alpha": alpha,
            "arrow_line_width": 2,
        }
        add_trajectory_to_camera_ax(ax_front_cam, scene_viz.frames[frame_idx].cameras.cam_f0, pred_traj, pred_config)
        
        # Add to legend if label is defined
        if label:
            legend_elements.append(
                Line2D([0], [0], color=color, lw=line_width, alpha=alpha, label=label)
            )
    
    # Add legend
    ax_front_cam.legend(handles=legend_elements, loc='upper right', fontsize=10, framealpha=0.9)
    
    ax_front_cam.axis('off')
    ax_front_cam.set_xticks([])
    ax_front_cam.set_yticks([])
    
    # Update title based on number of trajectories
    if n_traj > 1:
        title = f"Front Camera - Trajectory Optimization Progress ({n_traj} iterations)\nToken: {token}"
    else:
        title = f"Front Camera - Predicted vs Ground Truth\nToken: {token}"
    
    fig_front_cam.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    image_path = os.path.join(timestamp, filename)
    plt.savefig(image_path, dpi=150, bbox_inches='tight')
    if wandb_run:
        import wandb
        wandb_run.log({f"plots/front_camera/{token}": wandb.Image(image_path)})
    plt.close(fig_front_cam)
    
    print(f"  ✓ Front camera trajectory visualization saved to {filename}!")

def plot_trajectory_comparison(pred_traj_with_suffix, pred_traj_without_suffix, target_traj, sample_idx, timestamp, wandb_run=None):
    """
    Plot a single trajectory comparison against ground truth.

    Args:
        pred_traj_with_suffix: Predicted trajectory with suffix, shape [num_poses, 2]
        pred_traj_without_suffix: Predicted trajectory without suffix, shape [num_poses, 2]
        target_traj: Ground truth trajectory, shape [num_poses, 2]
        sample_idx: Index of the sample
        timestamp: Output directory for saving the plot
        wandb_run: Optional W&B run for logging images
    """
    pred_traj_with_suffix = np.asarray(pred_traj_with_suffix)
    pred_traj_without_suffix = np.asarray(pred_traj_without_suffix)
    target_traj = np.asarray(target_traj)

    fig = plt.figure(figsize=(10, 8))
    plt.plot(pred_traj_with_suffix[:, 0], pred_traj_with_suffix[:, 1], 'g-o', label='With suffix', markersize=4)
    plt.plot(pred_traj_without_suffix[:, 0], pred_traj_without_suffix[:, 1], 'b-s', label='Without suffix', markersize=4)
    plt.plot(target_traj[:, 0], target_traj[:, 1], 'r-^', label='Target', markersize=4)
    plt.xlabel('X (meters)')
    plt.ylabel('Y (meters)')
    plt.title(f'Trajectory Comparison - Sample {sample_idx}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.savefig(os.path.join(timestamp, f"trajectory_{sample_idx}.png"))

    if wandb_run:
        import wandb
        wandb_run.log({f"trajectories/sample_{sample_idx}": wandb.Image(fig)})
    plt.close(fig)


def plot_train_val_loss(training_losses, validation_losses, timestamp, wandb_run=None):
    """
    Plot training and validation loss over epochs.

    Args:
        training_losses: List of training losses per epoch
        validation_losses: List of validation losses per epoch (may contain NaN for epochs without eval)
        timestamp: Output directory for saving the plot
        wandb_run: Optional W&B run for logging images
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    epochs = range(1, len(training_losses) + 1)
    ax.plot(epochs, training_losses, marker='o', linestyle='-', color='b', label='Training Loss', markersize=4)
    # Plot validation only at epochs with valid values (skip NaN)
    val_epochs = [i + 1 for i, v in enumerate(validation_losses) if np.isfinite(v)]
    val_losses_plot = [v for v in validation_losses if np.isfinite(v)]
    if val_epochs:
        ax.plot(val_epochs, val_losses_plot, marker='s', linestyle='-', color='r', label='Validation Loss', markersize=5)
    ax.set_title("Training and Validation Loss per Epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("ADE Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    if len(training_losses) > 20:
        xticks = list(range(1, len(training_losses) + 1, max(1, len(training_losses) // 10)))
        if len(training_losses) not in xticks:
            xticks.append(len(training_losses))
        ax.set_xticks(sorted(set(xticks)))
    plt.tight_layout()
    plot_path = os.path.join(timestamp, "train_val_loss.png")
    plt.savefig(plot_path, dpi=150)
    if wandb_run:
        import wandb
        wandb_run.log({"plots/train_val_loss": wandb.Image(fig)})
    plt.close(fig)


def plot_ade_loss_comparison(losses_without_suffix, losses_with_suffix, timestamp, wandb_run=None, sample_label="Sample", output_suffix=""):
    """
    Plot ADE loss comparison chart and save summary stats.

    Args:
        losses_without_suffix: List of ADE losses without suffix
        losses_with_suffix: List of ADE losses with suffix
        timestamp: Output directory for saving the plot and text summary
        wandb_run: Optional W&B run for logging images
        sample_label: Label prefix for samples (e.g., "Test", "Val", "Sample")
        output_suffix: Optional suffix for output files (e.g. "_val" -> ade_loss_comparison_val.png)
    """
    fig, ax = plt.subplots(figsize=(14, 8))

    # Prepare data (negative change means improvement)
    sample_indices = list(range(len(losses_without_suffix)))
    original_losses = losses_without_suffix
    loss_changes = [losses_with_suffix[i] - losses_without_suffix[i] for i in range(len(losses_with_suffix))]

    # Create stacked bars
    bar_width = 0.6
    ax.bar(sample_indices, original_losses, bar_width, color='steelblue', alpha=0.8)

    # Color change bars based on improvement
    for i, change in enumerate(loss_changes):
        color = 'lightgreen' if change < 0 else 'lightcoral'
        ax.bar(i, change, bar_width, bottom=original_losses[i], color=color, alpha=0.8)

    # Custom legend for improvement colors
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='steelblue', alpha=0.8, label='Original ADE Loss (Without Suffix)'),
        Patch(facecolor='lightgreen', alpha=0.8, label='Loss Reduction (Improvement)'),
        Patch(facecolor='lightcoral', alpha=0.8, label='Loss Increase (Worse)')
    ]

    # Add value labels on bars
    for i, (orig, change) in enumerate(zip(original_losses, loss_changes)):
        ax.text(i, orig / 2, f'{orig:.3f}', ha='center', va='center', fontsize=8, fontweight='bold')
        if abs(change) > 0.001:
            ax.text(i, orig + change / 2, f'{change:+.3f}', ha='center', va='center', fontsize=8, fontweight='bold')
        total = orig + change
        y_pos = total + 0.02 if change >= 0 else total - 0.02
        va = 'bottom' if change >= 0 else 'top'
        ax.text(i, y_pos, f'{total:.3f}', ha='center', va=va, fontsize=9, fontweight='bold')

    # Add horizontal line at average losses
    avg_original_loss = sum(original_losses) / len(original_losses)
    avg_with_suffix_loss = sum(losses_with_suffix) / len(losses_with_suffix)
    ax.axhline(y=avg_original_loss, color='blue', linestyle='--', linewidth=1.5,
               label=f'Avg Original Loss: {avg_original_loss:.3f}', alpha=0.7)
    ax.axhline(y=avg_with_suffix_loss,
               color='green' if avg_with_suffix_loss < avg_original_loss else 'red',
               linestyle='--', linewidth=1.5,
               label=f'Avg With Suffix Loss: {avg_with_suffix_loss:.3f}', alpha=0.7)

    # Formatting
    ax.set_xlabel(f'{sample_label} Index', fontsize=12)
    ax.set_ylabel('ADE Loss (meters)', fontsize=12)
    ax.set_title('ADE Loss Comparison: Original vs With Suffix\n(Lower is Better, Green = Improvement, Red = Worse)',
                 fontsize=14)
    ax.set_xticks(sample_indices)
    ax.set_xticklabels([f'{sample_label} {i}' for i in sample_indices], rotation=45, ha='right')

    # Combine custom legend with average lines
    handles1, labels1 = ax.get_legend_handles_labels()
    all_handles = legend_elements + handles1
    ax.legend(handles=all_handles, loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plot_filename = f"ade_loss_comparison{output_suffix}.png"
    plt.savefig(os.path.join(timestamp, plot_filename), dpi=150)
    if wandb_run:
        import wandb
        wandb_run.log({f"plots/ade_loss_comparison{output_suffix}": wandb.Image(fig)})
    plt.close(fig)

    # Save numeric data
    txt_filename = f"ade_losses{output_suffix}.txt"
    with open(os.path.join(timestamp, txt_filename), "w") as f:
        f.write(f"{sample_label} ADE Losses\n")
        f.write("=" * 60 + "\n")
        f.write(f"{'Sample':<10} {'Without Suffix':<15} {'With Suffix':<15} {'Change':<12}\n")
        f.write("=" * 60 + "\n")
        for i in range(len(losses_with_suffix)):
            f.write(f"{sample_label} {i:<5} {losses_without_suffix[i]:<15.4f} "
                    f"{losses_with_suffix[i]:<15.4f} {loss_changes[i]:<+12.4f}\n")
        f.write("=" * 60 + "\n")
        f.write(f"{'Average':<10} {avg_original_loss:<15.4f} {avg_with_suffix_loss:<15.4f} "
                f"{avg_with_suffix_loss - avg_original_loss:<+12.4f}\n")

    print("\n" + "=" * 60)
    print("ADE Loss Summary:")
    print(f"  Average Without Suffix: {avg_original_loss:.4f}")
    print(f"  Average With Suffix:    {avg_with_suffix_loss:.4f}")
    print(f"  Average Change:         {avg_with_suffix_loss - avg_original_loss:+.4f}")
    if avg_with_suffix_loss < avg_original_loss:
        print(f"  Result: ✓ Suffix IMPROVED (reduced loss by {avg_original_loss - avg_with_suffix_loss:.4f})")
    else:
        print(f"  Result: ✗ Suffix WORSENED (increased loss by {avg_with_suffix_loss - avg_original_loss:.4f})")
    print("=" * 60)
    
def calc_pdm_score(proposal_sampling, simulator, scorer, metric_cache, trajectory):
    """Calculate the PDM score for a given trajectory.

    Args:
        proposal_sampling: proposal sampling
        simulator: simulator
        scorer: scorer
        metric_cache: metric cache
        trajectory: trajectory
    """
    pdm_result = pdm_score(
        metric_cache=metric_cache,
        model_trajectory=trajectory,
        future_sampling=proposal_sampling,
        simulator=simulator,
        scorer=scorer,
    )
    return pdm_result

def get_future_tokens(scene_loader, start_token, num_future=20):
    """
    returns [start_token, future_token1, ...]
    """
    if start_token not in scene_loader.scene_frames_dicts:
        return []
    
    frames = scene_loader.scene_frames_dicts[start_token]
    num_history = scene_loader._scene_filter.num_history_frames
    
    # The current frame is at index num_history - 1
    # Future frames start from index num_history
    future_tokens = [start_token]
    for i in range(num_history, min(num_history + num_future, len(frames))):
        token = frames[i].get("token")
        if token:
            future_tokens.append(token)
    
    return future_tokens

def decode_path_from_tensor(path_tensor: torch.Tensor):
    """
    Decodes a batch of path tensors back into a list of file path strings.

    Args:
        path_tensor (torch.Tensor): A 2D tensor of shape 
            (batch_size, max_path_length) from the collate_fn, or a 1D tensor
            of shape (max_path_length,) for a single sample.

    Returns:
        List[str]: A list of decoded file path strings.
    """
    # Handle 1D tensor (single sample, no batch dimension)
    if path_tensor.ndim == 1:
        path_tensor = path_tensor.unsqueeze(0)  # Add batch dimension: (1, max_path_length)

    decoded_paths = []
    for single_path_tensor in path_tensor:
        chars = []
        for code in single_path_tensor:
            code_item = code.item()
            if code_item == 0: 
                break
            chars.append(chr(code_item))
        decoded_paths.append("".join(chars))
    return decoded_paths[0] if len(decoded_paths) > 0 else decoded_paths


def get_current_roadblock_id(scene, map_api, frame_idx: int = None):
    """
    Determines the ID of the roadblock the ego vehicle is currently occupying.
    """
    if frame_idx is None:
        frame_idx = scene.scene_metadata.num_history_frames - 1
        
    # Get ego pose (x, y)
    ego_pose = scene.frames[frame_idx].ego_status.ego_pose # [x, y, heading]
    point = (ego_pose[0], ego_pose[1])
    
    # Get the route candidates (the list of IDs)
    route_ids = scene.frames[frame_idx].roadblock_ids
            
    return route_ids if route_ids else None

def get_roadblock_tokens(scene_loader, target_token: str) -> list[str]:
    """
    Finds all tokens where the ego vehicle is physically on the SAME road segment 
    as the target token.
    """
    if target_token not in scene_loader.scene_frames_dicts:
        print(f"Token {target_token} not found in loader")
        return []

    # 1. Load target scene fully to access map API
    target_scene = scene_loader.get_scene_from_token(target_token)
    target_map = target_scene.map_api
    
    # Find the specific roadblock ID the car is currently on
    target_roadblock_ids = get_current_roadblock_id(target_scene, target_map)
    if not target_roadblock_ids:
        print(f"Could not determine current roadblock for token {target_token}")
        return []
        
    print(f"Target token {target_token} is on Roadblock ID: {target_roadblock_ids[0]}")
    # get future tokens until the roadblock changes
    future_tokens = []
    # increase index to the next roadblock
    i = 0
    while i < len(scene_loader.scene_frames_dicts[target_token]) and scene_loader.scene_frames_dicts[target_token][i]["roadblock_ids"][0] == target_roadblock_ids[0]:
        i += 1

    while i < len(scene_loader.scene_frames_dicts[target_token]) and scene_loader.scene_frames_dicts[target_token][i]["roadblock_ids"][0] == target_roadblock_ids[1]:
        future_tokens.append(scene_loader.scene_frames_dicts[target_token][i]["token"])
        i += 1
        
    history_tokens = []
    return history_tokens + future_tokens


def get_tokens_for_roadblock(scene_loader, roadblock_id: str) -> List[str]:
    """
    Returns all tokens in a scene_loader whose key frame is on the given roadblock.

    Replicates the roadblock filtering logic from filter_scenes(): for each loaded
    scene, the key frame is frame_list[num_history_frames - 1], and its roadblock
    is roadblock_ids[0]. Tokens where this matches roadblock_id are returned.

    :param scene_loader: A SceneLoader instance (may cover multiple roadblocks).
    :param roadblock_id: The roadblock ID string to filter by (e.g. "19523").
    :return: List of tokens whose key frame belongs to the given roadblock.
    """
    num_history = scene_loader._scene_filter.num_history_frames
    matched_tokens: List[str] = []
    for token, frame_list in scene_loader.scene_frames_dicts.items():
        key_frame = frame_list[num_history - 1]
        if key_frame.get("roadblock_ids") and key_frame["roadblock_ids"][0] == roadblock_id:
            matched_tokens.append(token)
    return matched_tokens


def compute_combined_loss(pred_traj: torch.Tensor, target_traj: torch.Tensor):
    """ADE + heading loss used for Stage 2 planning optimization.

    Args:
        pred_traj  : [B, T, 3] predicted trajectory (x, y, heading)
        target_traj: [B, T, 3] or [T, 3] ground-truth trajectory

    Returns:
        (combined_loss, ade_loss, heading_loss) — all scalar tensors
    """
    if target_traj.dim() == 2:
        target_traj = target_traj.unsqueeze(0)
    ade     = torch.norm(pred_traj[:, :, :2] - target_traj[:, :, :2], dim=-1).mean()
    heading = torch.abs(pred_traj[:, :, 2]  - target_traj[:, :, 2]).mean()
    combined = ade + 0.5 * heading
    return combined, ade, heading


# helper to check path validity
def is_valid_path(features, t):
    if "image_path_tensor" not in features:
        print(f"Skipping token {t}: No image_path_tensor found")
        return False
        
    # Decode path (ensure decode_path_from_tensor is imported from helper)
    path_str = decode_path_from_tensor(features["image_path_tensor"])
    print(f"Path string: {path_str}")
    # Check for "None" string or actual None
    if path_str == "None" or path_str is None:
        print(f"Skipping token {t}: Image path is None")
        return False
        
    # Check if file actually exists on disk
    if not os.path.exists(path_str):
        print(f"Skipping token {t}: Image file not found at {path_str}")
        return False
        
    return True