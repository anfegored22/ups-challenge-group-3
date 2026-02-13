import torch
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    _compute_mask_indices,
    _sample_negative_indices,
)


def build_pretraining_labels(
    model,
    input_values,
    attention_mask,
    mask_time_prob,
    mask_time_length,
    num_negatives,
    device,
):
    """Build mask and negative indices expected by Wav2Vec2ForPreTraining."""
    batch_size, raw_sequence_length = input_values.shape

    feature_sequence_length = model._get_feat_extract_output_lengths(raw_sequence_length)
    feature_sequence_length = int(feature_sequence_length)

    if attention_mask is None:
        attention_mask = torch.ones_like(input_values, dtype=torch.long, device=device)

    feature_attention_mask = model._get_feature_vector_attention_mask(
        feature_sequence_length, attention_mask
    )

    mask_time_indices = _compute_mask_indices(
        shape=(batch_size, feature_sequence_length),
        mask_prob=mask_time_prob,
        mask_length=mask_time_length,
        attention_mask=feature_attention_mask.cpu().numpy(),
        min_masks=1,
    )
    sampled_negative_indices = _sample_negative_indices(
        features_shape=(batch_size, feature_sequence_length),
        num_negatives=num_negatives,
        mask_time_indices=mask_time_indices,
    )

    return (
        torch.tensor(mask_time_indices, dtype=torch.bool, device=device),
        torch.tensor(sampled_negative_indices, dtype=torch.long, device=device),
    )
