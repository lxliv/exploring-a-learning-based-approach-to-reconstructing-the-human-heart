"""Using a trained model on a scan."""
import torch
import torch.nn.functional as F

from .data import centre_fit, prepare_image, resized_shape
from .model import UNet


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(path):
    checkpoint = torch.load(path, map_location=device(), weights_only=True)
    model = UNet(width=checkpoint["width"]).to(device())
    model.load_state_dict(checkpoint["weights"])
    return model.eval()


@torch.no_grad()
def predict(model, image, spacing):
    """Label a whole (H, W, slices) scan. The answer is the same shape as the scan."""
    x = prepare_image(image, spacing).to(device())
    # Average the answer for the normal and mirrored slices: a cheap accuracy boost
    probs = torch.cat([
        (model(b).softmax(1) + model(b.flip(-1)).softmax(1).flip(-1)) / 2 for b in x.split(8)
    ])
    # Undo the crop and the rescaling, so we are back on the original pixel grid
    probs = centre_fit(probs, *resized_shape(image.shape, spacing))
    probs = F.interpolate(probs, size=image.shape[:2], mode="bilinear", align_corners=False)
    return probs.argmax(1).permute(1, 2, 0).byte().cpu().numpy()
