# SOWMIYA-SELVANATHAN
Simple GAN for Handwritten Digit Image Generation using MNIST
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
latent_dim = 100
img_dim = 784
batch_size = 64
lr = 0.0002
epochs = 20
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, img_dim),
            nn.Tanh()
        )

    def forward(self, z):
        return self.model(z)
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(img_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = torchvision.datasets.MNIST(
    root='./data', train=True, transform=transform, download=True)

loader = torch.utils.data.DataLoader(
    dataset, batch_size=batch_size, shuffle=True)
G = Generator()
D = Discriminator()

criterion = nn.BCELoss()
optimizer_G = torch.optim.Adam(G.parameters(), lr)
optimizer_D = torch.optim.Adam(D.parameters(), lr)
for epoch in range(epochs):
    for images, _ in loader:
        images = images.view(images.size(0), -1)

        # Real labels
        real_labels = torch.ones(images.size(0), 1)
        fake_labels = torch.zeros(images.size(0), 1)

        # ---- Train Discriminator ----
        outputs = D(images)
        d_loss_real = criterion(outputs, real_labels)

        z = torch.randn(images.size(0), latent_dim)
        fake_images = G(z)
        outputs = D(fake_images.detach())
        d_loss_fake = criterion(outputs, fake_labels)

        d_loss = d_loss_real + d_loss_fake
        optimizer_D.zero_grad()
        d_loss.backward()
        optimizer_D.step()

        # ---- Train Generator ----
        outputs = D(fake_images)
        g_loss = criterion(outputs, real_labels)

        optimizer_G.zero_grad()
        g_loss.backward()
        optimizer_G.step()

    print(f"Epoch [{epoch+1}/{epochs}], D Loss: {d_loss.item():.4f}, G Loss: {g_loss.item():.4f}")
