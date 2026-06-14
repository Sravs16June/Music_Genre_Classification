import torch
import torchvision.models as models
import torchvision.transforms as transforms

from PIL import Image


class ImageProcessor:

    def __init__(self):

        self.model = (
            models.resnet18(
                pretrained=True
            )
        )

        self.model.eval()

        self.labels = [
            "pop",
            "rock",
            "classical",
            "hiphop"
        ]

        self.transform = (
            transforms.Compose([

                transforms.Resize(
                    (224,224)
                ),

                transforms.ToTensor()

            ])
        )


    def classify_cover(
        self,
        image_path
    ):

        img = (
            Image
            .open(
                image_path
            )
            .convert(
                "RGB"
            )
        )

        img = (
            self.transform(
                img
            )
            .unsqueeze(
                0
            )
        )

        with torch.no_grad():

            output = (
                self.model(
                    img
                )
            )

            pred = (
                torch.argmax(
                    output
                )
                .item()
            )

        return self.labels[
            pred %
            len(
                self.labels
            )
        ]