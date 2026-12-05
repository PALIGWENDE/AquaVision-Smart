import torch

from aquavision.losses import (
    LSGANLoss,
    color_balance_loss,
    edge_consistency_loss,
    sobel_magnitude,
)
from aquavision.models import PatchDiscriminator, ResnetGenerator


def test_generator_preserves_shape_and_range():
    g = ResnetGenerator(ngf=8, n_blocks=2)
    x = torch.rand(2, 3, 128, 128) * 2 - 1
    y = g(x)
    assert y.shape == x.shape
    assert y.min() >= -1 and y.max() <= 1


def test_generator_is_fully_convolutional():
    g = ResnetGenerator(ngf=8, n_blocks=1)
    assert g(torch.zeros(1, 3, 96, 160)).shape == (1, 3, 96, 160)


def test_discriminator_outputs_patch_map():
    d = PatchDiscriminator(ndf=8)
    out = d(torch.zeros(2, 3, 128, 128))
    assert out.shape[0] == 2 and out.shape[1] == 1
    assert out.shape[2] > 1 and out.shape[3] > 1  # carte de patches, pas un scalaire


def test_lsgan_loss_zero_when_perfect():
    loss = LSGANLoss()
    assert loss(torch.ones(4, 1, 8, 8), True).item() == 0
    assert loss(torch.zeros(4, 1, 8, 8), False).item() == 0


def test_edge_loss_zero_for_identical_images():
    x = torch.rand(2, 3, 32, 32) * 2 - 1
    assert edge_consistency_loss(x, x.clone()).item() < 1e-5


def test_edge_loss_invariant_to_global_contrast():
    x = torch.rand(1, 3, 32, 32) * 2 - 1
    assert edge_consistency_loss(x, 0.5 * x).item() < 1e-3


def test_edge_loss_penalises_blur():
    x = torch.rand(1, 3, 32, 32) * 2 - 1
    blurred = torch.nn.functional.avg_pool2d(x, 5, stride=1, padding=2)
    assert edge_consistency_loss(x, blurred).item() > 0.1


def test_sobel_detects_vertical_edge():
    x = -torch.ones(1, 3, 16, 16)
    x[..., 8:] = 1
    mag = sobel_magnitude(x)
    assert mag[0, 0, 8, 7] > mag[0, 0, 8, 2]


def test_color_loss_zero_for_gray_and_positive_for_greenish():
    gray = torch.zeros(1, 3, 8, 8)
    green = torch.zeros(1, 3, 8, 8)
    green[:, 1] = 0.8
    assert color_balance_loss(gray).item() == 0
    assert color_balance_loss(green).item() > 0
