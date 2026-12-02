"""GCI-GANomaly architecture and paper losses."""

import torch
from torch import nn
from torch.nn import functional as F

LATENT_SIZE = 256
COSINE_EPS = 1e-8


def convolution_blocks():
    layers = []
    channels = (1, 64, 128, 256, 512)
    for source, target in zip(channels, channels[1:]):
        layers.extend([
            nn.Conv2d(source, target, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(target),
            nn.LeakyReLU(0.2, inplace=True),
        ])
    return nn.Sequential(*layers)


def encoder():
    return nn.Sequential(convolution_blocks(), nn.Conv2d(512, LATENT_SIZE, 4))


def decoder():
    layers = []
    channels = (LATENT_SIZE, 512, 256, 128, 64)
    for index, (source, target) in enumerate(zip(channels, channels[1:])):
        stride, padding = (1, 0) if index == 0 else (2, 1)
        layers.extend([
            nn.ConvTranspose2d(source, target, 4, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(target),
            nn.ReLU(inplace=True),
        ])
    layers.extend([nn.ConvTranspose2d(64, 1, 4, stride=2, padding=1), nn.Tanh()])
    return nn.Sequential(*layers)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = encoder()
        self.decode = decoder()
        self.reencode = encoder()

    def forward(self, image):
        latent = self.encode(image)
        reconstruction = self.decode(latent)
        return reconstruction, latent, self.reencode(reconstruction)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = convolution_blocks()
        # Fig. 11 and Eq. (23) require two classes; Table I lists 256 here.
        self.classifier = nn.Conv2d(512, 2, 4)

    def forward(self, image):
        return self.classifier(self.features(image)).flatten(1)


def initialize_weights(layer):
    if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(layer.weight, mean=0.0, std=0.02)
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)
    elif isinstance(layer, nn.BatchNorm2d):
        nn.init.normal_(layer.weight, mean=1.0, std=0.02)
        nn.init.zeros_(layer.bias)


def anomaly_score(latent, reconstructed_latent):
    similarity = F.cosine_similarity(latent.flatten(1), reconstructed_latent.flatten(1), dim=1, eps=COSINE_EPS)
    return (1 - similarity).clamp(0, 2)


def generator_losses(image, reconstruction, latent, reconstructed_latent, real_features, reconstructed_features):
    # Per-pixel mean for the contextual term and an outer batch mean for Eq. (21).
    contextual = F.l1_loss(reconstruction, image)
    encoding = anomaly_score(latent, reconstructed_latent).mean()
    difference = real_features.flatten(1) - reconstructed_features.flatten(1).mean(dim=0)
    adversarial = torch.linalg.vector_norm(difference, dim=1).mean()
    return contextual, encoding, adversarial


def discriminator_loss(real_logits, reconstructed_logits):
    targets = torch.zeros(len(real_logits), dtype=torch.long, device=real_logits.device)
    return F.cross_entropy(real_logits, targets) + F.cross_entropy(reconstructed_logits, targets + 1)
