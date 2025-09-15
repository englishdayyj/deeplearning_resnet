import os
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import models
from torchvision import transforms
from utilscam import GradCAM, show_cam_on_image, center_crop_img
from model import resnext50_32x4d as create_model
import SimpleITK
import cv2
from skimage import io, exposure, img_as_uint, img_as_float
def main(img_path,savepath,weightpath):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    #model = models.mobilenet_v3_large(pretrained=True)
    #target_layers = [model.features[-1]]

    # model = models.vgg16(pretrained=True)
    # target_layers = [model.features]

    model = create_model(num_classes=2)#.to(device)
    model.load_state_dict(torch.load(weightpath, map_location='cpu'))
    target_layers = [model.layer4]

    # model = models.regnet_y_800mf(pretrained=True)
    # target_layers = [model.trunk_output]

    # model = models.efficientnet_b0(pretrained=True)
    # target_layers = [model.features]

    data_transform = transforms.Compose([transforms.ToTensor(),
                                   transforms.Resize(256),
                                   transforms.CenterCrop(224),
                                   transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5])
                                   ])
    # load image
    img_path = img_path
    assert os.path.exists(img_path), "file: '{}' dose not exist.".format(img_path)
    #img = Image.open(img_path).convert('RGB')
    #img = np.array(img, dtype=np.uint8)
    for center in os.listdir(img_path):
        for cla in os.listdir(os.path.join(img_path, center)):
            for image in os.listdir(os.path.join(img_path,center, cla)):
                img = SimpleITK.ReadImage(os.path.join(img_path,center, cla,image))
                img = SimpleITK.GetArrayFromImage(img)
                #img = img[int(img.shape[0] / 2 - 1):int(img.shape[0] / 2 + 2), :, :]
                img = img.transpose(2, 1, 0)
                img = img.astype(np.float32)
                img = exposure.rescale_intensity(img, out_range="float32")
                rat = img.shape[1] / 256
                newhigh = int(img.shape[0] / rat)
                newimg = cv2.resize(img, dsize=(256, newhigh))
                higrat = int((newhigh - 224) / 2)
                newimg = newimg[higrat:higrat + 224, 16:240]

                # [C, H, W]
                img_tensor = data_transform(img)
                # expand batch dimension
                # [C, H, W] -> [N, C, H, W]
                input_tensor = torch.unsqueeze(img_tensor, dim=0)

                cam = GradCAM(model=model, target_layers=target_layers, use_cuda=False)
                target_category = int(cla)  # tabby, tabby cat
                # target_category = 254  # pug, pug-dog

                grayscale_cam = cam(input_tensor=input_tensor, target_category=target_category)

                grayscale_cam = grayscale_cam[0, :]
                visualization = show_cam_on_image(newimg.astype(dtype=np.float32) / 255.,
                                                  grayscale_cam,
                                                  use_rgb=True)
                #plt.imshow(visualization)
                #plt.show()
                if not os.path.exists(os.path.join(savepath, center, cla)):  # 如果路径不存在
                    os.makedirs(os.path.join(savepath, center, cla))
                newsavepath = os.path.join(savepath,center,cla,image[:-7]+".jpg")
                plt.imsave(newsavepath,visualization)


if __name__ == '__main__':
    img_path = "/home/sky/deepdata"
    savepath = "/mnt/f/3.CAM"
    weightpath = "/mnt/f/0.OriginData/codedata/res/weights/model-3,valauc0.817,valacc0.771,testauc0.754,testacc0.796.pth"
    main(img_path,savepath,weightpath)
