from transformers.models.mllama.modeling_mllama import MllamaForConditionalGeneration, MllamaConfig, MllamaVisionModel, MllamaForCausalLM, MllamaPreTrainedModel, MllamaVisionConfig
from transformers.modeling_outputs import BaseModelOutput
from torch import nn
import torch 
import os
import warnings
from dreamer.dreamer import Dreamer
from typing import List, Optional, Tuple, Union
from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.models.mllama.modeling_mllama import _prepare_cross_attention_mask
from transformers.models.mllama.image_processing_mllama import convert_to_rgb, make_list_of_images, is_valid_list_of_images
import numpy as np
from typing import List, Optional, Union
from gym.spaces import Box, Discrete, Dict
from transformers.models.mllama.processing_mllama import build_string_from_input, get_cross_attention_token_mask, convert_sparse_cross_attention_mask_to_dense
from transformers.image_processing_utils import BaseImageProcessor, BatchFeature
from transformers.processing_utils import ImagesKwargs, ProcessingKwargs, ProcessorMixin, Unpack
from transformers.models.mllama.processing_mllama import  MllamaImagesKwargs, MllamaProcessor, MllamaProcessorKwargs
from transformers.tokenization_utils_base import (
    PreTokenizedInput,
    TextInput,
)
# from llama_recipes.models.processor import get_module
from pathlib import Path

from transformers.image_utils import (
    IMAGENET_STANDARD_MEAN,
    IMAGENET_STANDARD_STD,
    ChannelDimension,
    ImageInput,
    PILImageResampling,
    infer_channel_dimension_format,
    is_valid_image,
    is_vision_available,
    to_numpy_array,
    validate_preprocess_arguments,
)
from transformers.utils import TensorType, logging
from robomimic.config.base_config import Config
from PIL import Image
import PIL
from types import ModuleType
import sys
import importlib

class MllamaWMConfig:
    r"""
    This is the configuration class to store the configuration of a [`MllamaForConditionalGeneration`]. It is used to instantiate an
    Mllama model according to the specified arguments, defining the model architecture. Instantiating a configuration
    with the defaults will yield a similar configuration to that of the Mllama-9B.

    e.g. [meta-llama/Llama-3.2-11B-Vision](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision)

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.

    Args:
        vision_config (`Union[AutoConfig, dict]`, *optional*, defaults to `MllamaVisionConfig`):
            The config object or dictionary of the vision backbone.
        text_config (`Union[AutoConfig, dict]`, *optional*, defaults to `MllamaTextConfig`):
            The config object or dictionary of the text backbone.
        image_token_index (`int`, *optional*, defaults to 128256):
            The image token index to encode the image prompt.

    Example:

    ```python
    >>> from transformers import MllamaForConditionalGeneration, MllamaConfig, MllamaVisionConfig, MllamaTextConfig

    >>> # Initializing a CLIP-vision config
    >>> vision_config = MllamaVisionConfig()

    >>> # Initializing a Llama config
    >>> text_config = MllamaTextConfig()

    >>> # Initializing a mllama-11b style configuration
    >>> configuration = MllamaConfig(vision_config, text_config)

    >>> # Initializing a model from the mllama-11b style configuration
    >>> model = MllamaForConditionalGeneration(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```"""

    def __init__(
        self,
        mllama_config : MllamaConfig,
        wm_config = None,
    ):

        self.mllama_config = mllama_config
        self.wm_config = wm_config
        
class MultiModalProjector(nn.Module):
            def __init__(self, vision_output_dim, text_config_hidden_size):
                super(MultiModalProjector, self).__init__()
                self.multi_modal_linear = nn.Linear(vision_output_dim, text_config_hidden_size, bias=True)

            def forward(self, x):
                return self.multi_modal_linear(x)     
class MllamaForConditionalGenerationWM(MllamaForConditionalGeneration):
    _supports_quantized_cache = False  # quant cache not supported in encoder-decoder setting

    def __init__(self, config: MllamaConfig):
        config.vision_config.max_num_tiles = 1
        self.text_config_hidden_size = config.text_config.hidden_size
        self.vision_output_dim = config.vision_config.vision_output_dim
        self.embed_output_dim = config.wm_config['defaults']['dyn_deter'] + config.wm_config['defaults']['dyn_stoch']
        self.use_additional_projection = config.wm_config['defaults']['use_additional_projection']
        
        super().__init__(config)
        if self.use_additional_projection:
            self.embed_to_img_projector = MultiModalProjector(self.embed_output_dim, self.vision_output_dim)#.vision_output_dim)
        else: 
            self.embed_to_img_projector = MultiModalProjector(self.embed_output_dim, self.text_config_hidden_size)#.vision_output_dim)
        
        self.max_num_tiles = 1
        self.wm_config = config.wm_config
        self.num_patches = 1
        self.vision_model = None
       
        self.post_init()
    

        
    def initialize_vision_model(self):
        wm_config = Config(self.wm_config['defaults'])

        # robomimic Config may return a nested Config placeholder for missing keys.
        # Coerce ensemble knobs to ints so Dreamer comparisons are always valid.
        def _set_int_default(key, default):
            value = getattr(wm_config, key, None)
            if isinstance(value, Config) or value is None:
                value = default
            setattr(wm_config, key, int(value))

        _set_int_default("reward_ensemble_size", 1)
        _set_int_default("reward_ensemble_subsample", 1)
        _set_int_default("cont_ensemble_size", 1)
        _set_int_default("cont_ensemble_subsample", 1)
        _set_int_default("critic_ensemble_size", 1)
        _set_int_default("critic_ensemble_subsample", 2)

        action_space = Box(-1, 1, shape = wm_config.action_space)
        wm_config.num_actions = action_space.n if hasattr(action_space, "n") else action_space.shape[0]

        obs_space = {}
        for key, value in wm_config.observation_space.items():
            if 'robot' in key:
                obs_space[key] = Box(-1, 1, shape = value)
            else: 
                obs_space[key] = Box(0, 1, shape = value)
        obs_space = Dict(obs_space)
        print('loading world model from ckpt path', wm_config.from_ckpt)
        self.wm_model = Dreamer.from_pretrained(path = wm_config.from_ckpt, obs_space = obs_space,
                                                act_space = action_space,
                                                config = wm_config,
                                                dataset = None,
                                                logger = None,
                                                expert_dataset= None).to(torch.float32)
        self.wm_model.requires_grad_(requires_grad=False)
        self.wm_model.eval()
        
    def process_batch_vision(self, images, states, actions, is_first, is_terminal, actual_lengths):
        wm_inputs = {}

        if states is None or actions is None or is_first is None or is_terminal is None:
            raise ValueError("states/actions/is_first/is_terminal are required for WM latent extraction")

        B, T = states.shape[:2]
        if T > self.num_history_images + self.imagined_steps:
            # Keep existing chunking behavior used by the original loader path.
            chunk = 6
            if images is not None:
                _, _, H, W, C = images.shape
                images = images.reshape(-1, T // chunk, H, W, C)
            states = states.reshape(-1, T // chunk, states.shape[-1])
            actions = actions.reshape(-1, T // chunk, actions.shape[-1])
            is_first = is_first.reshape(-1, T // chunk, 1)
            is_terminal = is_terminal.reshape(-1, T // chunk, 1)
            actual_lengths = actual_lengths.reshape(B * chunk)

        img_keys = self.wm_config['defaults'].get('obs_keys', [])
        if images is not None and len(img_keys) > 0:
            _, _, H, _, _ = images.shape
            if len(img_keys) == 1:
                wm_inputs[img_keys[0]] = images
            elif len(img_keys) == 2:
                wm_inputs[img_keys[0]] = images[:, :, : H // 2,]
                wm_inputs[img_keys[1]] = images[:, :, H // 2 :,]
            else:
                raise ValueError(f"Unsupported number of obs image keys: {len(img_keys)}")
        elif len(img_keys) > 0:
            # State-only runtime can still use WM configs with image keys by injecting zero-images.
            obs_space = self.wm_config['defaults'].get('observation_space', {})
            for key in img_keys:
                shape = obs_space.get(key, [64, 64, 3])
                h, w, c = int(shape[0]), int(shape[1]), int(shape[2])
                wm_inputs[key] = torch.zeros((states.shape[0], states.shape[1], h, w, c), device=states.device)

        wm_inputs['state'] = states
        wm_inputs['action'] = actions
        wm_inputs['is_first'] = is_first[:, :, 0]
        wm_inputs['is_terminal'] = is_terminal[:, :, 0]

        batch_embeds = self.wm_model._wm.get_latent(
            wm_inputs,
            mode=self.latent_mode,
            imagined_steps=self.imagined_steps,
            actual_lengths=actual_lengths,
            sample_size=self.sample_size,
            total_steps=self.num_images,
        )

        B2, T_hat, _ = batch_embeds.shape
        if T > self.num_history_images + self.imagined_steps:
            batch_embeds = batch_embeds.reshape(B2 // 6, T_hat * 6, -1)
        return batch_embeds
    
    def init_dataset_config(self, config):
        self.latent_mode = config.latent_mode 
        self.num_history_images = config.num_history_images
        self.imagined_steps = config.imagined_steps
        self.num_images = config.num_images
        self.sample_size = config.sample_size
        self.start_index = config.start_index
        
    def prepare_inputs_for_generation(
        self,
        input_ids=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        pixel_values=None,
        actions = None,
        states = None,
        is_first = None,
        is_terminal = None,
        lengths = None,
        aspect_ratio_ids=None,
        aspect_ratio_mask=None,
        cross_attention_mask=None,
        past_key_values=None,
        use_cache=False,
        cache_position=None,
        num_logits_to_keep=None,
        **kwargs,
    ):
        # Overwritten -- in specific circumstances we don't want to forward image inputs to the model

        # If we have cache: let's slice `input_ids` through `cache_position`, to keep only the unprocessed tokens
        # Exception 1: when passing input_embeds, input_ids may be missing entries
        # Exception 2: some generation methods do special slicing of input_ids, so we don't need to do it here
        if past_key_values is not None:
            if inputs_embeds is not None:  # Exception 1
                input_ids = input_ids[:, -cache_position.shape[0] :]
            elif input_ids.shape[1] != cache_position.shape[0]:  # Default case (the "else", a no op, is Exception 2)
                input_ids = input_ids[:, cache_position]

        # TODO: we have no attention_mask so this won't work, check if we really won't need attention mask and find another way
        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1] :]

                # This `clone` call is needed to avoid recapturing cuda graphs with `torch.compile`'s  `mode="reduce-overhead`, as otherwise the input `position_ids` would have various stride during the decoding. Here, simply using `.contiguous()` is not sufficient as in the batch size = 1 case, `position_ids` is already contiguous but with varying stride which retriggers a capture.
                position_ids = position_ids.clone(memory_format=torch.contiguous_format)

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and cache_position[0] == 0:
            model_inputs = {"inputs_embeds": inputs_embeds, "input_ids": None}
        else:
            # The clone here is for the same reason as for `position_ids`.
            model_inputs = {"input_ids": input_ids.clone(memory_format=torch.contiguous_format), "inputs_embeds": None}

        if num_logits_to_keep is not None:
            model_inputs["num_logits_to_keep"] = num_logits_to_keep

        model_inputs.update(
            {
                "position_ids": position_ids,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "attention_mask": attention_mask,
                "cross_attention_mask": cross_attention_mask,
            }
        )

        # If we're in pre-fill or cacheless decoding step, then we need pixel_values and aspect ratios
        # to compute image hidden states, otherwise they are cached within each cross attn layer
        if cache_position[0] == 0:
            model_inputs["pixel_values"] = pixel_values
            model_inputs['actions'] = actions
            model_inputs['states'] = states
            model_inputs['is_first'] = is_first
            model_inputs['is_terminal'] = is_terminal
            model_inputs['lengths'] = lengths
            model_inputs["aspect_ratio_ids"] = aspect_ratio_ids
            model_inputs["aspect_ratio_mask"] = aspect_ratio_mask

        return model_inputs
    def _freeze_embeddings(self):
        """Freezes the wm layer."""
        for param in self.wm_model.parameters():
            param.requires_grad = False
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.FloatTensor] = None,
        states: Optional[torch.FloatTensor] = None,
        actions: Optional[torch.FloatTensor] = None,
        is_first: Optional[torch.BoolTensor] = None,
        is_terminal: Optional[torch.BoolTensor] = None,
        lengths: Optional[torch.LongTensor] = None,
        aspect_ratio_mask: Optional[torch.Tensor] = None,
        aspect_ratio_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cross_attention_mask: Optional[torch.Tensor] = None,
        cross_attention_states: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_logits_to_keep: int = 0,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
                config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
                (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

            num_logits_to_keep (`int`, *optional*):
                Calculate logits for the last `num_logits_to_keep` tokens. If `0`, calculate logits for all
                `input_ids` (special case). Only last token logits are needed for generation, and calculating them only for that
                token can save memory, which becomes pretty significant for long sequences or large vocabulary size.


        Returns:

        Example:

        ```python
        >>> from PIL import Image
        >>> import requests
        >>> from transformers import AutoProcessor, MllamaForConditionalGeneration

        >>> checkpoint = "meta-llama/Llama-3.2-11B-Vision"
        >>> model = MllamaForConditionalGeneration.from_pretrained(checkpoint)
        >>> processor = AutoProcessor.from_pretrained(checkpoint)

        >>> prompt = "<|image|>If I had to write a haiku for this one"
        >>> url = "https://www.ilankelman.org/stopsigns/australia.jpg"
        >>> image = Image.open(requests.get(url, stream=True).raw)

        >>> inputs = processor(text=prompt, images=image, return_tensors="pt")

        >>> # Generate
        >>> output = model.generate(**inputs, max_new_tokens=15)

        >>> prompt_len = inputs.input_ids.shape[-1]
        >>> generated_ids = output[:, prompt_len:]
        >>> generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        >>> print(generated_text)
        [', it would be:.\\nA stop sign in Chinatown.\\n']
        ```
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if pixel_values is not None and inputs_embeds is not None:
            raise ValueError(
                "You cannot specify both pixel_values and inputs_embeds at the same time, and must specify either one"
            )

        if pixel_values is not None and cross_attention_states is not None:
            raise ValueError("`pixel_values` and `cross_attention_states` cannot be provided simultaneously")

        if pixel_values is not None or (
            states is not None and actions is not None and is_first is not None and is_terminal is not None
        ):
            vision_outputs = self.process_batch_vision(
                images=pixel_values,
                actions=actions,
                states=states,
                is_first=is_first,
                is_terminal=is_terminal,
                actual_lengths=lengths,
            )
            origin_vision_outputs = self.embed_to_img_projector(vision_outputs.to(self.dtype))
            if self.use_additional_projection:
                origin_vision_outputs = self.multi_modal_projector(origin_vision_outputs)

            cross_attention_states = origin_vision_outputs.to(self.dtype)
            cross_attention_states = cross_attention_states.reshape(-1, cross_attention_states.shape[-2], self.hidden_size)
        

        if cross_attention_mask is not None:
   
            
            cross_attention_mask, full_text_row_masked_out_mask = _prepare_cross_attention_mask(
                cross_attention_mask,
                num_vision_tokens=self.num_patches,
                dtype=self.dtype,
            )
        else:
            full_text_row_masked_out_mask = None

        if cross_attention_mask is not None and cache_position is not None:
            cross_attention_mask = cross_attention_mask[:, :, cache_position]
            full_text_row_masked_out_mask = full_text_row_masked_out_mask[:, :, cache_position]

        outputs = self.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cross_attention_states=cross_attention_states,
            cross_attention_mask=cross_attention_mask,
            full_text_row_masked_out_mask=full_text_row_masked_out_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
            return_dict=return_dict,
            cache_position=cache_position,
            num_logits_to_keep=num_logits_to_keep,
        )

        return outputs


class MllamaWMImageProcessor(BaseImageProcessor):
    """
    Constructs a Mllama image processor.

    Args:
        do_convert_rgb (`bool`, *optional*, defaults to `True`):
            Whether to convert the image to RGB. This is useful if the input image is of a different format e.g. RGBA.
            Only has an effect if the input image is in the PIL format.
        do_resize (`bool`, *optional*, defaults to `True`):
            Whether to resize the image.
        size (`Dict[str, int]`, *optional*, defaults to `self.size`):
            Size of the image tile. Should be a dictionary containing 'height' and 'width' keys, both with integer values.
            The height and width values should be equal.
        resample (`int`, *optional*, defaults to `Resampling.BILINEAR`):
            Resampling filter to use if resizing the image. This can be one of the enum `PILImageResampling`. Only
            has an effect if `do_resize` is set to `True`.
        do_rescale (`bool`, *optional*, defaults to `True`):
            Whether to rescale the image.
        rescale_factor (`float`, *optional*, defaults to 0.0):
            Rescale factor to rescale the image by if `do_rescale` is set to `True`.
        do_normalize (`bool`, *optional*, defaults to `True`):
            Whether to normalize the image.
        image_mean (`float` or `List[float]`, *optional*, defaults to `self.image_mean`):
            Image mean to use for normalization. Only has an effect if `do_normalize` is set to `True`.
        image_std (`float` or `List[float]`, *optional*, defaults to `self.image_std`):
            Image standard deviation to use for normalization. Only has an effect if `do_normalize` is set to
            `True`.
        do_pad (`bool`, *optional*, defaults to `True`):
            Whether or not to pad the images to the largest height and width in the batch.
        max_image_tiles (`int`, *optional*, defaults to 4):
            The maximum number of tiles to split the image into.
    """

    model_input_names = ["pixel_values", "num_tiles", "aspect_ratio_ids", "aspect_ratio_mask"]

    def __init__(
        self,
        do_convert_rgb: bool = True,
        do_resize: bool = True,
        # size: Optional[Dict[str, int]] = None,
        # resample: PILImageResampling = PILImageResampling.BILINEAR,
        # do_rescale: bool = True,
        # rescale_factor: float = 1 / 255,
        # do_normalize: bool = True,
        # image_mean: Optional[Union[float, List[float]]] = None,
        # image_std: Optional[Union[float, List[float]]] = None,
        # do_pad: bool = True,
        # max_image_tiles: int = 4,
        config: Config = None,
        device: str = 'auto',
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.do_convert_rgb = do_convert_rgb
        self.do_resize = do_resize
        self.max_image_tiles = 1


    
    def __call__(self, images, states, actions, is_first, is_terminal, lengths, **kwargs) -> BatchFeature:
        """Preprocess an image or a batch of images. with actions and states, is_first"""
        return self.preprocess(images, states, actions, is_first, is_terminal,lengths, **kwargs)
    def preprocess(
        self,
        images: ImageInput,
        states: np.ndarray,
        actions: np.ndarray,
        is_first: np.ndarray,
        is_terminal: np.ndarray,
        lengths: np.ndarray,
        do_convert_rgb: Optional[bool] = None,
        do_resize: Optional[bool] = None,
  
        return_tensors: Optional[Union[str, TensorType]] = None,
    ):
        """
        Preprocess a batch of images.

        Args:
            images (`ImageInput`):
                A list of images to preprocess.
            do_convert_rgb (`bool`, *optional*, defaults to `self.do_convert_rgb`):
                Whether to convert the image to RGB.
            do_resize (`bool`, *optional*, defaults to `self.do_resize`):
                Whether to resize the image.
            size (`Dict[str, int]`, *optional*, defaults to `self.size`):
                Size of the image tile. Should be a dictionary containing 'height' and 'width' keys, both with integer values.
                The height and width values should be equal.
            resample (`int`, *optional*, defaults to `self.resample`):
                Resampling filter to use if resizing the image. This can be one of the enum `PILImageResampling`. Only
                has an effect if `do_resize` is set to `True`.
            do_rescale (`bool`, *optional*, defaults to `self.do_rescale`):
                Whether to rescale the image.
            rescale_factor (`float`, *optional*, defaults to `self.rescale_factor`):
                Rescale factor to rescale the image by if `do_rescale` is set to `True`.
            do_normalize (`bool`, *optional*, defaults to `self.do_normalize`):
                Whether to normalize the image.
            image_mean (`float` or `List[float]`, *optional*, defaults to `self.image_mean`):
                Image mean to use for normalization. Only has an effect if `do_normalize` is set to `True`.
            image_std (`float` or `List[float]`, *optional*, defaults to `self.image_std`):
                Image standard deviation to use for normalization. Only has an effect if `do_normalize` is set to
                `True`.
            do_pad (`bool`, *optional*, defaults to `self.do_pad`):
                Whether or not to pad the images to the largest height and width in the batch.
            max_image_tiles (`int`, *optional*, defaults to `self.max_image_tiles`):
                The maximum number of tiles to split the image into.
            input_data_format (`ChannelDimension` or `str`, *optional*):
                The channel dimension format for the input image. If unset, the channel dimension format is inferred
                from the input image. Can be one of:
                - `"channels_first"` or `ChannelDimension.FIRST`: image in (num_channels, height, width) format.
                - `"channels_last"` or `ChannelDimension.LAST`: image in (height, width, num_channels) format.
                - `"none"` or `ChannelDimension.NONE`: image in (height, width) format.
            return_tensors (`str` or `TensorType`, *optional*):
                The type of tensors to return. Can be one of:
                - Unset: Return a list of `np.ndarray`.
                - `TensorType.TENSORFLOW` or `'tf'`: Return a batch of type `tf.Tensor`.
                - `TensorType.PYTORCH` or `'pt'`: Return a batch of type `torch.Tensor`.
                - `TensorType.NUMPY` or `'np'`: Return a batch of type `np.ndarray`.
                - `TensorType.JAX` or `'jax'`: Return a batch of type `jax.numpy.ndarray`.

        Returns:
            `BatchFeature` of the following structure:
                - **pixel_values** (`TensorType`): The preprocessed pixel values.
                - **aspect_ratio_ids** (`TensorType`): The aspect ratio ids of the images.
                - **num_tiles** (`List[List[int]]`): The number of tiles for each image in the batch.
        """
    

        images_list = make_list_of_images(images)

        ## Only convert to RGB if images are PIL Images, not if they're already numpy arrays
        if self.do_convert_rgb:
            images_list = [[convert_to_rgb(image) if not isinstance(image, np.ndarray) else image for image in images] for images in images_list]

        images_list = [[to_numpy_array(image).astype(np.float32) for image in images] for images in images_list]
        num_tiles = [[1 for _ in images] for images in images_list]
        
        encoded_inputs = BatchFeature(
            data={
                "pixel_values": images_list,#batch_embeds,
                'states': states,
                'actions': actions,
                'is_first': is_first,
                'is_terminal': is_terminal,
                'lengths': lengths,

            },
            tensor_type=return_tensors,
        )
        encoded_inputs["num_tiles"] = num_tiles


        return encoded_inputs
    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, os.PathLike],
        cache_dir: Optional[Union[str, os.PathLike]] = None,
        force_download: bool = False,
        local_files_only: bool = False,
        token: Optional[Union[str, bool]] = None,
        revision: str = "main",
        new_type = None,
        **kwargs,
    ):
        r"""
        Instantiate a type of [`~image_processing_utils.ImageProcessingMixin`] from an image processor.

        Args:
            pretrained_model_name_or_path (`str` or `os.PathLike`):
                This can be either:

                - a string, the *model id* of a pretrained image_processor hosted inside a model repo on
                  huggingface.co.
                - a path to a *directory* containing a image processor file saved using the
                  [`~image_processing_utils.ImageProcessingMixin.save_pretrained`] method, e.g.,
                  `./my_model_directory/`.
                - a path or url to a saved image processor JSON *file*, e.g.,
                  `./my_model_directory/preprocessor_config.json`.
            cache_dir (`str` or `os.PathLike`, *optional*):
                Path to a directory in which a downloaded pretrained model image processor should be cached if the
                standard cache should not be used.
            force_download (`bool`, *optional*, defaults to `False`):
                Whether or not to force to (re-)download the image processor files and override the cached versions if
                they exist.
            resume_download:
                Deprecated and ignored. All downloads are now resumed by default when possible.
                Will be removed in v5 of Transformers.
            proxies (`Dict[str, str]`, *optional*):
                A dictionary of proxy servers to use by protocol or endpoint, e.g., `{'http': 'foo.bar:3128',
                'http://hostname': 'foo.bar:4012'}.` The proxies are used on each request.
            token (`str` or `bool`, *optional*):
                The token to use as HTTP bearer authorization for remote files. If `True`, or not specified, will use
                the token generated when running `huggingface-cli login` (stored in `~/.huggingface`).
            revision (`str`, *optional*, defaults to `"main"`):
                The specific model version to use. It can be a branch name, a tag name, or a commit id, since we use a
                git-based system for storing models and other artifacts on huggingface.co, so `revision` can be any
                identifier allowed by git.


                <Tip>

                To test a pull request you made on the Hub, you can pass `revision="refs/pr/<pr_number>"`.

                </Tip>

            return_unused_kwargs (`bool`, *optional*, defaults to `False`):
                If `False`, then this function returns just the final image processor object. If `True`, then this
                functions returns a `Tuple(image_processor, unused_kwargs)` where *unused_kwargs* is a dictionary
                consisting of the key/value pairs whose keys are not image processor attributes: i.e., the part of
                `kwargs` which has not been used to update `image_processor` and is otherwise ignored.
            subfolder (`str`, *optional*, defaults to `""`):
                In case the relevant files are located inside a subfolder of the model repo on huggingface.co, you can
                specify the folder name here.
            kwargs (`Dict[str, Any]`, *optional*):
                The values in kwargs of any keys which are image processor attributes will be used to override the
                loaded values. Behavior concerning key/value pairs whose keys are *not* image processor attributes is
                controlled by the `return_unused_kwargs` keyword parameter.

        Returns:
            A image processor of type [`~image_processing_utils.ImageProcessingMixin`].

        Examples:

        ```python
        # We can't instantiate directly the base class *ImageProcessingMixin* so let's show the examples on a
        # derived class: *CLIPImageProcessor*
        image_processor = CLIPImageProcessor.from_pretrained(
            "openai/clip-vit-base-patch32"
        )  # Download image_processing_config from huggingface.co and cache.
        image_processor = CLIPImageProcessor.from_pretrained(
            "./test/saved_model/"
        )  # E.g. image processor (or model) was saved using *save_pretrained('./test/saved_model/')*
        image_processor = CLIPImageProcessor.from_pretrained("./test/saved_model/preprocessor_config.json")
        image_processor = CLIPImageProcessor.from_pretrained(
            "openai/clip-vit-base-patch32", do_normalize=False, foo=False
        )
        assert image_processor.do_normalize is False
        image_processor, unused_kwargs = CLIPImageProcessor.from_pretrained(
            "openai/clip-vit-base-patch32", do_normalize=False, foo=False, return_unused_kwargs=True
        )
        assert image_processor.do_normalize is False
        assert unused_kwargs == {"foo": False}
        ```"""
        kwargs["cache_dir"] = cache_dir
        kwargs["force_download"] = force_download
        kwargs["local_files_only"] = local_files_only
        kwargs["revision"] = revision

        use_auth_token = kwargs.pop("use_auth_token", None)
        if use_auth_token is not None:
            warnings.warn(
                "The `use_auth_token` argument is deprecated and will be removed in v5 of Transformers. Please use `token` instead.",
                FutureWarning,
            )
            if token is not None:
                raise ValueError(
                    "`token` and `use_auth_token` are both specified. Please set only the argument `token`."
                )
            token = use_auth_token

        if token is not None:
            kwargs["token"] = token

        image_processor_dict, kwargs = cls.get_image_processor_dict(pretrained_model_name_or_path, **kwargs)
        if new_type is not None:
            image_processor_dict['image_processor_type'] = new_type
            image_processor_dict['config'] = kwargs['config']
            image_processor_dict['device'] = kwargs['device_map']
        return cls.from_dict(image_processor_dict, **kwargs)
   
class MllamaImagesKwargs(ImagesKwargs, total=False):
    max_image_tiles: Optional[int]
    config : Config


class MllamaProcessorKwargs(ProcessingKwargs, total=False):
    images_kwargs: MllamaImagesKwargs

    _defaults = {
        "image_kwargs": {
            "max_image_tiles": 1,
            "config": Config(),
            'device': 'auto',
        },
        
    }
class MllamaWMProcessor(ProcessorMixin):
    r"""
    Constructs a Mllama processor which wraps [`MllamaImageProcessor`] and
    [`PretrainedTokenizerFast`] into a single processor that inherits both the image processor and
    tokenizer functionalities. See the [`~MllamaProcessor.__call__`] and [`~OwlViTProcessor.decode`] for more
    information.
    The preferred way of passing kwargs is as a dictionary per modality, see usage example below.
        ```python
        from transformers import MllamaProcessor
        from PIL import Image

        processor = MllamaProcessor.from_pretrained("meta-llama/Llama-3.2-11B-Vision")

        processor(
            images=your_pil_image,
            text=["<|image|>If I had to write a haiku for this one"],
            images_kwargs = {"size": {"height": 448, "width": 448}},
            text_kwargs = {"padding": "right"},
            common_kwargs = {"return_tensors": "pt"},
        )
        ```

    Args:
        image_processor ([`MllamaImageProcessor`]):
            The image processor is a required input.
        tokenizer ([`PreTrainedTokenizer`, `PreTrainedTokenizerFast`]):
            The tokenizer is a required input.

    """

    attributes = ["image_processor", "tokenizer"]
    image_processor_class = "MllamaImageProcessor" 
    tokenizer_class = "PreTrainedTokenizerFast"

    def __init__(self, image_processor, tokenizer):
        self.image_token = "<|image|>"
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.python_token = "<|python_tag|>"
        self.python_token_id = tokenizer.convert_tokens_to_ids(self.python_token)
        self.bos_token = tokenizer.bos_token
        self.chat_template = tokenizer.chat_template
        super().__init__(image_processor, tokenizer)
    
    


    def init_dataset_config(self, config) -> None:
        self.latent_mode = config.latent_mode 
        self.num_history_images = config.num_history_images
        self.imagined_steps = config.imagined_steps
        self.num_images = config.num_images
        self.start_index = config.start_index
        
    def __call__(
        self,
        images: Optional[ImageInput] = None,
        states: Optional[np.ndarray] = None,
        actions: Optional[np.ndarray] = None,
        is_first: Optional[np.ndarray] = None,
        is_terminal: Optional[np.ndarray] = None,   
        lengths: Optional[np.ndarray] = None,
        text: Optional[Union[TextInput, PreTokenizedInput, List[TextInput], List[PreTokenizedInput]]] = None,

        **kwargs: Unpack[MllamaProcessorKwargs],
    ) -> BatchFeature:
        """
        Main method to prepare text(s) and image(s) to be fed as input to the model. This method forwards the `text`
        arguments to PreTrainedTokenizerFast's [`~PreTrainedTokenizerFast.__call__`] if `text` is not `None` to encode
        the text. To prepare the image(s), this method forwards the `images` arguments to
        MllamaImageProcessor's [`~MllamaImageProcessor.__call__`] if `images` is not `None`. Please refer
        to the docstring of the above two methods for more information.

        Args:
            images (`PIL.Image.Image`, `np.ndarray`, `torch.Tensor`, `List[PIL.Image.Image]`, `List[np.ndarray]`, `List[torch.Tensor]`):
                The image or batch of images to be prepared. Each image can be a PIL image, NumPy array or PyTorch
                tensor. Both channels-first and channels-last formats are supported.
            text (`str`, `List[str]`, `List[List[str]]`):
                The sequence or batch of sequences to be encoded. Each sequence can be a string or a list of strings
                (pretokenized string). If the sequences are provided as list of strings (pretokenized), you must set
                `is_split_into_words=True` (to lift the ambiguity with a batch of sequences).
            return_tensors (`str` or [`~utils.TensorType`], *optional*):
                If set, will return tensors of a particular framework. Acceptable values are:
                    - `'tf'`: Return TensorFlow `tf.constant` objects.
                    - `'pt'`: Return PyTorch `torch.Tensor` objects.
                    - `'np'`: Return NumPy `np.ndarray` objects.
                    - `'jax'`: Return JAX `jnp.ndarray` objects.
        Returns:
            [`BatchFeature`]: A [`BatchFeature`] with the following fields:

            - **input_ids** -- List of token ids to be fed to a model. Returned when `text` is not `None`.
            - **attention_mask** -- List of indices specifying which tokens should be attended to by the model (when
              `return_attention_mask=True` or if *"attention_mask"* is in `self.model_input_names` and if `text` is not
              `None`).
            - **pixel_values** -- Pixel values to be fed to a model. Returned when `images` is not `None`.
            TODO: add aspect_ratio_ids and aspect_ratio_mask and cross_attention_mask
        """
        if text is None and images is None:
            raise ValueError("You must specify either text or images.")

        output_kwargs = self._merge_kwargs(
            MllamaProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )

        text_kwargs = output_kwargs["text_kwargs"]
        images_kwargs = output_kwargs["images_kwargs"]
        common_kwargs = output_kwargs["common_kwargs"]

        data = {}
        if text is not None:
            if isinstance(text, str):
                text = [text]
            elif not (isinstance(text, (list, tuple)) and all(isinstance(t, str) for t in text)):
                raise ValueError("Invalid input text. Please provide a string, or a list of strings")
            n_images_in_text = [t.count(self.image_token) for t in text]
            text = [build_string_from_input(text_item, self.bos_token, self.image_token) for text_item in text]
            _ = text_kwargs.pop("padding_side", None)  # hack until padding-side is an accepted kwarg by tokenizers
            encoding = self.tokenizer(text, **text_kwargs)
            data.update(encoding)
        n_images_in_images = [0]
        if images is not None:
            images = make_list_of_images(images)
            n_images_in_images = [len(sample) for sample in images]

        # State-only mode: if prompt has image tokens but no image batch was supplied,
        # synthesize placeholder images so token/image accounting remains valid.
        if images is None and text is not None and max(n_images_in_text) > 0:
            placeholder = np.zeros((128, 64, 3), dtype=np.uint8)
            images = []
            for n_img in n_images_in_text:
                images.append([PIL.Image.fromarray(placeholder, "RGB") for _ in range(n_img)])
            images = make_list_of_images(images)
            n_images_in_images = [len(sample) for sample in images]

        if text is not None:
            if any(batch_img == 0 for batch_img in n_images_in_text) and not all(
                batch_img == 0 for batch_img in n_images_in_text
            ):
                raise ValueError(
                    "If a batch of text is provided, there should be either no images or at least one image per sample"
                )
            if n_images_in_images[0] != self.num_history_images + self.imagined_steps + self.start_index and n_images_in_images[0] != self.num_history_images + self.imagined_steps and n_images_in_images[0] % (self.num_history_images+self.imagined_steps) != 0 and sum(n_images_in_images) != sum(n_images_in_text) and n_images_in_images[0] != self.num_history_images and n_images_in_images[0] != self.start_index + self.num_history_images:
                if images is None:
                    raise ValueError("No image were provided, but there are image tokens in the prompt")
                else:
                    raise ValueError(
                        f"The number of image token (either {n_images_in_text[0]} or {self.num_history_images} or {self.num_history_images+self.imagined_steps} or {self.num_history_images + self.imagined_steps + self.start_index} or {self.start_index + self.num_history_images}) should be the same as in the number of provided images ({n_images_in_images[0]})"
                    )
            if n_images_in_text[0] != self.num_images and n_images_in_text[0] % self.num_images != 0:
                raise ValueError(
                    f"The number of image token ({n_images_in_text[0]}) in text should be the same as the number of image latent to generate({self.num_images})"
                )

        if images is not None:
            image_features = self.image_processor(images, states, actions, is_first, is_terminal, lengths, **images_kwargs)
            num_tiles = image_features.pop("num_tiles")
            data.update(image_features)

        # Create cross attention mask
        if images is not None and text is not None:
            cross_attention_token_mask = [
                get_cross_attention_token_mask(token_ids, self.image_token_id) for token_ids in encoding["input_ids"]
            ]
            cross_attention_mask = convert_sparse_cross_attention_mask_to_dense(
                cross_attention_token_mask,
                num_tiles=num_tiles,
                max_num_tiles=self.image_processor.max_image_tiles,
                length=max(len(input_ids) for input_ids in encoding["input_ids"]),
            )
            data["cross_attention_mask"] = cross_attention_mask

        return_tensors = common_kwargs.pop("return_tensors", None)
        batch_feature = BatchFeature(data=data, tensor_type=return_tensors)

        return batch_feature
    def batch_decode(self, *args, **kwargs):
        """
        This method forwards all its arguments to PreTrainedTokenizerFast's [`~PreTrainedTokenizer.batch_decode`]. Please
        refer to the docstring of this method for more information.
        """
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        """
        This method forwards all its arguments to PreTrainedTokenizerFast's [`~PreTrainedTokenizer.decode`]. Please refer to
        the docstring of this method for more information.
        """
        return self.tokenizer.decode(*args, **kwargs)

    @property
    def model_input_names(self):
        tokenizer_input_names = self.tokenizer.model_input_names
        image_processor_input_names = self.image_processor.model_input_names
        return list(tokenizer_input_names + image_processor_input_names + ["cross_attention_mask"])
