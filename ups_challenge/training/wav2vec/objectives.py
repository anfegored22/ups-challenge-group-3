from dataclasses import dataclass

import torch
import torch.nn.functional as F


def _get_scalar_loss(outputs, field_name, device):
    """Safely read a scalar loss tensor from model outputs.

    Args:
        outputs: Hugging Face pretraining model output object.
        field_name (str): Name of the loss attribute to read (for example,
            ``"contrastive_loss"`` or ``"diversity_loss"``).
        device (torch.device): Device used for the fallback zero tensor.

    Returns:
        torch.Tensor: Scalar tensor (shape ``[]``). Returns ``0.0`` on
        ``device`` when the requested field is missing.
    """
    value = getattr(outputs, field_name, None)
    if value is None:
        return torch.tensor(0.0, device=device)
    return value


def _get_output_device(outputs):
    """Infer the device used by the model outputs.

    Args:
        outputs: Hugging Face pretraining model output object.

    Returns:
        torch.device: Device of the first tensor found among
        ``projected_states``, ``projected_quantized_states``, or ``loss``.
        Falls back to CPU when none are present.
    """
    for field_name in ("projected_states", "projected_quantized_states", "loss"):
        value = getattr(outputs, field_name, None)
        if torch.is_tensor(value):
            return value.device
    return torch.device("cpu")


def _compute_masked_prediction_loss(outputs, mask_time_indices):
    """Compute MSE between projected and quantized states on masked frames.

    Args:
        outputs: Hugging Face pretraining model output object containing:
            - ``projected_states`` (torch.FloatTensor): shape
              ``[batch_size, frame_length, proj_dim]``.
            - ``projected_quantized_states`` (torch.FloatTensor): shape
              ``[batch_size, frame_length, proj_dim]``.
        mask_time_indices (torch.BoolTensor | None): Mask selecting the time
            steps used for the objective, shape ``[batch_size, frame_length]``.
            If ``None`` (or if all values are ``False``), all time steps are
            used.

    Returns:
        torch.Tensor: Scalar MSE loss tensor with shape ``[]``.

    Raises:
        ValueError: If required projected tensors are missing from ``outputs``.
    """
    projected_states = getattr(outputs, "projected_states", None)
    projected_quantized_states = getattr(outputs, "projected_quantized_states", None)

    if projected_states is None or projected_quantized_states is None:
        raise ValueError(
            "Masked prediction objective requires projected_states and "
            "projected_quantized_states in model outputs."
        )

    targets = projected_quantized_states.detach()
    if mask_time_indices is None:
        mask_time_indices = torch.ones(
            projected_states.shape[:2],
            dtype=torch.bool,
            device=projected_states.device,
        )

    if mask_time_indices.sum() == 0:
        mask_time_indices = torch.ones_like(mask_time_indices, dtype=torch.bool)

    pred_masked = projected_states[mask_time_indices]
    target_masked = targets[mask_time_indices]
    return F.mse_loss(pred_masked, target_masked)


@dataclass
class Wav2VecObjective:
    """Weighted objective for Wav2Vec2 pretraining losses.

    Attributes:
        objective_name (str): One of ``"contrastive"``, ``"masked_pred"``,
            or ``"hybrid"``.
        contrastive_weight (float): Weight for ``outputs.contrastive_loss``.
        diversity_weight (float): Weight for ``outputs.diversity_loss``.
        masked_weight (float): Weight for masked prediction MSE loss.
    """
    objective_name: str = "contrastive"
    contrastive_weight: float = 1.0
    diversity_weight: float = 1.0
    masked_weight: float = 1.0

    def compute(self, outputs, mask_time_indices=None):
        """Compute the selected objective and logging metrics.

        Args:
            outputs: Hugging Face pretraining model output object. Depending on
                ``objective_name``, this method uses:
                - ``contrastive_loss``: scalar tensor ``[]``.
                - ``diversity_loss``: scalar tensor ``[]``.
                - ``projected_states`` and ``projected_quantized_states``:
                  tensors with shape ``[batch_size, frame_length, proj_dim]``.
            mask_time_indices (torch.BoolTensor | None): Optional frame mask for
                masked prediction objective, shape
                ``[batch_size, frame_length]``.

        Returns:
            tuple[torch.Tensor, dict[str, float]]:
                - total_loss: Scalar tensor with shape ``[]``.
                - metrics: Dictionary with float values for
                  ``contrastive``, ``diversity``, ``masked``, and ``loss``.

        Raises:
            ValueError: If ``objective_name`` is unsupported.
        """
        device = _get_output_device(outputs)
        contrastive_loss = _get_scalar_loss(outputs, "contrastive_loss", device)
        diversity_loss = _get_scalar_loss(outputs, "diversity_loss", device)
        masked_loss = torch.tensor(0.0, device=device)
        if self.objective_name in {"masked_pred", "hybrid"}:
            masked_loss = _compute_masked_prediction_loss(outputs, mask_time_indices)

        if self.objective_name == "contrastive":
            total_loss = (
                self.contrastive_weight * contrastive_loss
                + self.diversity_weight * diversity_loss
            )
        elif self.objective_name == "masked_pred":
            total_loss = self.masked_weight * masked_loss
        elif self.objective_name == "hybrid":
            total_loss = (
                self.contrastive_weight * contrastive_loss
                + self.diversity_weight * diversity_loss
                + self.masked_weight * masked_loss
            )
        else:
            raise ValueError(
                f"Unsupported objective '{self.objective_name}'. "
                "Choose from: contrastive, masked_pred, hybrid."
            )

        metrics = {
            "contrastive": float(contrastive_loss.detach().item()),
            "diversity": float(diversity_loss.detach().item()),
            "masked": float(masked_loss.detach().item()),
            "loss": float(total_loss.detach().item()),
        }
        return total_loss, metrics


def build_objective(
    objective_name="contrastive",
    contrastive_weight=1.0,
    diversity_weight=1.0,
    masked_weight=1.0,
):
    """Create a configured :class:`Wav2VecObjective` instance.

    Args:
        objective_name (str): Objective variant to optimize.
        contrastive_weight (float): Weight for contrastive loss.
        diversity_weight (float): Weight for diversity loss.
        masked_weight (float): Weight for masked prediction loss.

    Returns:
        Wav2VecObjective: Objective helper used during training.
    """
    return Wav2VecObjective(
        objective_name=objective_name,
        contrastive_weight=contrastive_weight,
        diversity_weight=diversity_weight,
        masked_weight=masked_weight,
    )
