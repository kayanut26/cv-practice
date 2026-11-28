# import torch
import cv2 as cv
# from torchvision import transforms, models
from main import read_image

# model = models.alexnet(weights=models.AlexNet_Weights.DEFAULT)

# model.classifier[-1] = torch.nn.Identity()
# model.eval()

img = read_image("/home/kayanut26/cv-practice/ZhichinVV/Practice2/data/mountains.jpg")

# if img.ndim == 2:
#     img = cv.cvtColor(img, cv.COLOR_GRAY2RGB)
# elif img.shape[2] == 4:
#     img = cv.cvtColor(img, cv.COLOR_BGRA2RGB)
# else:
#     img = cv.cvtColor(img, cv.COLOR_BGR2RGB)

# transform = transforms.Compose([
#     transforms.ToTensor(),
#     transforms.Resize((224, 224), antialias=True),
#     transforms.Normalize(
#         mean=[0.485, 0.456, 0.406], 
#         std=[0.229, 0.224, 0.225]
#     )
# ])

# img2 = transform(img)
# img2 = img2.unsqueeze(0)

# with torch.no_grad(): 
#     print(model(img2).shape)
    
    

# #print(model)

from FeatureExtractor import CnnExtractorBase

ext = CnnExtractorBase()
v = ext.detect_and_compute(img)
