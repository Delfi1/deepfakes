import os
import random

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.optim as optim
import torch.utils.data
import torchvision.datasets as dset
import torchvision.transforms as transforms
import torchvision.utils as vutils
from IPython.display import HTML

import model


def main():
    dataset = dset.ImageFolder(
        root=model.dataroot,
        transform=transforms.Compose(
            [
                transforms.Resize(model.image_size),
                transforms.CenterCrop(model.image_size),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        ),
    )

    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=model.batch_size, shuffle=True, num_workers=model.workers
    )

    # Show some training images
    real_batch = next(iter(dataloader))
    device = torch.device("cuda:0" if (torch.cuda.is_available()) else "cpu")

    plt.figure(figsize=(8, 8))
    plt.axis("off")
    plt.title("Training Images")
    plt.imshow(
        np.transpose(
            vutils.make_grid(
                real_batch[0].to(device)[:64], padding=2, normalize=True
            ).cpu(),
            (1, 2, 0),
        )
    )
    plt.show()

    # Number of GPUs available
    ngpu = 1
    netG = model.Generator(ngpu).to(device)
    netG.apply(model.weights_init)
    print(netG)

    netD = model.Discriminator(ngpu).to(device)
    netD.apply(model.weights_init)
    print(netD)

    model.train(device, netD, netG, dataloader)


if __name__ == "__main__":
    main()
