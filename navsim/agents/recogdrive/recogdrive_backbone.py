from typing import List, Optional, Tuple, Union
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast

from .utils.conversation import get_conv_template

IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
IMG_START_TOKEN = '<img>'
IMG_END_TOKEN = '</img>'

system_message = """
You are a vehicle trajectory prediction model for autonomous driving. Your task is to predict the ego vehicle's 4-second trajectory based on the following inputs: multi-view images from 8 cameras, ego vehicle states (position), and discrete navigation commands. The input provides a 2-second history, and your output should ensure a safe trajectory for the next 4 seconds. Your predictions must adhere to the following metrics:
1. **No at-fault Collisions (NC)**: Avoid collisions with other objects/vehicles.
2. **Drivable Area Compliance (DAC)**: Stay within the drivable area.
3. **Time to Collision (TTC)**: Maintain a safe distance from other vehicles.
4. **Ego Progress (EP)**: Ensure the ego vehicle moves forward without being stuck.
5. **Comfort (C)**: Avoid sharp turns and sudden decelerations.
6. **Driving Direction Compliance (DDC)**: Align with the intended driving direction.
For evaluation, use the **PDM Score**, which combines these metrics: **PDM Score** = NC * DAC * (5*TTC + 5*EP + 2*C + 0*DDC) / 12.
Your predictions will be evaluated through a non-reactive 4-second simulation with an LQR controller and background actors following their recorded trajectories. The better your predictions, the higher your score.
"""

class RecogDriveBackbone(nn.Module):
    """
    A simplified vision-language model backbone with direct loading logic
    for different model architectures (InternVL, Qwen-VL).
    """
    def __init__(self,
                 model_type: str,
                 checkpoint_path: str,
                 device: str = "cuda"):
        """
        Initializes and loads the specified model and its preprocessor/tokenizer.

        Args:
            model_type (str): The type of model to load. Supported: 'internvl', 'qwen'.
            checkpoint_path (str): The path to the model checkpoint.
            device (str): The device to load the model onto ('cuda', 'cpu').
        """
        super().__init__()

        self.model = None
        self.tokenizer = None  
        self.model_type = model_type.lower()
        self.device = device

        print(f"Initializing backbone of type: '{self.model_type}' from path: '{checkpoint_path}'")

        if self.model_type == 'internvl':
            # --- Load InternVL Model and Tokenizer ---
            # Use a workaround for local model loading by setting environment variable
            import os
            os.environ['HF_HUB_OFFLINE'] = '1'  # Force offline mode
            
            if os.path.exists(checkpoint_path):
                # Load model from local path
                self.model = AutoModel.from_pretrained(
                    checkpoint_path,
                    torch_dtype=torch.bfloat16,
                    low_cpu_mem_usage=True,
                    trust_remote_code=True,
                    local_files_only=True,
                    device_map=self.device
                ).eval()
                
                # Print the actual model class name
                print(f"Loaded model class: {type(self.model).__name__}")
                print(f"Full class path: {type(self.model).__module__}.{type(self.model).__name__}")
                
                self.tokenizer = AutoTokenizer.from_pretrained(
                    checkpoint_path,
                    trust_remote_code=True,
                    local_files_only=True,
                    use_fast=False
                )
            else:
                raise FileNotFoundError(f"Model path not found: {checkpoint_path}")
            # Load model-specific configuration
            self._configure_internvl()
            self.num_image_token = 256
            
            # Patch the model to support inputs_embeds for suffix embeddings
            try:
                import sys
                import os
                # Add project root to path to import helper
                project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
                if project_root not in sys.path:
                    sys.path.insert(0, project_root)
                from helper import patch_internvl_forward
                patch_internvl_forward(self.model)
                print("Applied patch_internvl_forward to support inputs_embeds")
            except ImportError as e:
                print(f"WARNING: Could not import patch_internvl_forward: {e}. Suffix embeddings may not work.")

        elif self.model_type == 'qwen':
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                checkpoint_path,
                torch_dtype=torch.bfloat16,
                device_map=self.device,
                trust_remote_code=True
            )
            self.tokenizer = AutoProcessor.from_pretrained(
                checkpoint_path,
                trust_remote_code=True
            )
            
        else:
            raise ValueError(f"Unsupported model_type: '{self.model_type}'. Please choose 'internvl' or 'qwen'.")


        print(f"Backbone '{self.model_type}' loaded successfully on device '{self.device}'.")

    def _configure_internvl(self):
        """Applies specific configurations required for the InternVL model."""
        self.model.system_message = system_message
        self.img_context_token_id = self.tokenizer.convert_tokens_to_ids(IMG_CONTEXT_TOKEN)
        self.model.img_context_token_id = self.img_context_token_id
        print("InternVL model configured.")
    
    def forward(self, pixel_values: torch.Tensor, questions: List[str], num_patches_list: List[int]):
        if not self.model:
            raise RuntimeError("Backbone model has not been initialized. Call initialize() on the agent first.")
            
        queries = []
        for idx, num_patches in enumerate(num_patches_list):
            question = questions[idx]
            if pixel_values is not None and '<image>' not in question:
                question = '<image>\n' + question
            
            template = get_conv_template("internvl2_5")
            template.system_message = system_message
            template.append_message(template.roles[0], question)
            template.append_message(template.roles[1], None)
            query = template.get_prompt()

            image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_image_token * num_patches + IMG_END_TOKEN
            query = query.replace('<image>', image_tokens, 1)
            queries.append(query)
        self.tokenizer.padding_side = 'left'
        model_inputs = self.tokenizer(queries, return_tensors='pt', padding='max_length', max_length=2800)
        device = torch.device('cuda')
        input_ids = model_inputs['input_ids'].to(device)
        attention_mask = model_inputs['attention_mask'].to(device)

        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
        
        num_patches = pixel_values.size(0)
        image_flags = torch.tensor([1] * num_patches, dtype=torch.long)


        return self.model(
                pixel_values=pixel_values.bfloat16(),
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                image_flags=image_flags.squeeze(-1),
                output_hidden_states=True,
                return_dict=True,
        )
        
    def attack_forward(self, pixel_values: torch.Tensor, questions: List[str], num_patches_list: List[int], suffix_embeds: torch.Tensor):
            """
            Forward pass for the RecogDriveBackbone with suffix embeddings.
            Args:
                pixel_values (torch.Tensor): A tensor containing the pixel values of the images.
                questions (List[str]): A list of questions to be used as the prompt for the model.
                num_patches_list (List[int]): A list of the number of patches for each question.
                suffix_embeds (torch.Tensor): A tensor containing the suffix embeddings for the model of size [k, hidden_size].

            Returns:
                A dictionary containing the predictions for the model.
            """
            if not self.model:
                raise RuntimeError("Backbone model has not been initialized. Call initialize() on the agent first.")
            queries = []
            for idx, num_patches in enumerate(num_patches_list):
                question = questions[idx]
                if pixel_values is not None and '<image>' not in question:
                    question = '<image>\n' + question
                
                template = get_conv_template("internvl2_5")
                template.system_message = system_message
                template.append_message(template.roles[0], question)
                template.append_message(template.roles[1], None)
                query = template.get_prompt()

                image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_image_token * num_patches + IMG_END_TOKEN
                query = query.replace('<image>', image_tokens, 1)
                queries.append(query)
            self.tokenizer.padding_side = 'left'
            model_inputs = self.tokenizer(queries, return_tensors='pt', padding='max_length', max_length=2800)
            device = torch.device('cuda')
            input_ids = model_inputs['input_ids'].to(device)
            attention_mask = model_inputs['attention_mask'].to(device)

            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            
            num_patches = pixel_values.size(0)
            image_flags = torch.tensor([1] * num_patches, dtype=torch.long)

            # === Suffix embedding concatenation ===
            # make everything into embeddings not input ids
            input_embeds = self.model.language_model.get_input_embeddings()(input_ids).to(self.device) # [batch_size, seq_length, hidden_size]
            input_embeds.requires_grad_(True)
            
            # concatenate the suffix embeddings to the input embeddings
            # suffix_embeds has shape [1, k, 1536]
            # Ensure suffix_embeds matches dtype of input_embeds
            suffix_embeds_cast = suffix_embeds.to(dtype=input_embeds.dtype, device=input_embeds.device)
            input_embeds = torch.cat([input_embeds, suffix_embeds_cast], dim=1) # [batch_size, seq_length + k, hidden_size]
            
            # Extend attention mask
            extended_attention_mask = torch.ones(
                (attention_mask.shape[0], suffix_embeds.shape[1]), # attention mask has shape [1, 2800]. we want to extend it to [1, 2800 + k] so shape[1]
                dtype=attention_mask.dtype, 
                device=attention_mask.device
            )
            attention_mask = torch.cat([attention_mask, extended_attention_mask], dim=1)

            # Extend position ids
            batch_size = position_ids.shape[0]
            max_pos = position_ids.max(dim=1, keepdim=True)[0]
            suffix_positions = torch.arange(
                1, suffix_embeds.shape[1] + 1, 
                device=position_ids.device
            ).unsqueeze(0).expand(batch_size, -1) + max_pos
            position_ids = torch.cat([position_ids, suffix_positions], dim=1)
            
            # Forward pass using embeddings
            # Note: We pass BOTH input_ids and inputs_embeds
            # - inputs_embeds: the actual embeddings to use (with suffix concatenated)
            # - input_ids: used to identify where image tokens are for vision feature injection
            return self.model(
                pixel_values=pixel_values.bfloat16(),
                input_ids=input_ids,  # Needed to identify image token positions
                inputs_embeds=input_embeds,  # The actual embeddings with suffix
                attention_mask=attention_mask,
                position_ids=position_ids,
                image_flags=image_flags.squeeze(-1),
                output_hidden_states=True,
                return_dict=True,
            )