import os
import json
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import SimpleITK
from model import swin_base_patch4_window12_384_in22k as create_model
from skimage import io, exposure, img_as_uint, img_as_float
import numpy as np
import SimpleITK as sitk

list_data = pd.DataFrame()
li = []
for i in range(0,12):
    li.append(0.5)

def resample_image(itk_image, out_size=[448, 448, 30]):
    original_spacing = itk_image.GetSpacing()
    original_size = itk_image.GetSize()

    # 根据输出out_spacing设置新的size
    out_spacing = [
        (original_size[0] * original_spacing[0] / out_size[0]),
        (original_size[1] * original_spacing[1] / out_size[1]),
        (original_size[2] * original_spacing[2] / out_size[2])
    ]

    resample = sitk.ResampleImageFilter()
    resample.SetSize(out_size)
    resample.SetOutputSpacing(out_spacing)

    resample.SetOutputDirection(itk_image.GetDirection())
    resample.SetOutputOrigin(itk_image.GetOrigin())
    resample.SetTransform(sitk.Transform())
    resample.SetDefaultPixelValue(itk_image.GetPixelIDValue())

    resample.SetInterpolator(sitk.sitkBSpline)

    return resample.Execute(itk_image)
def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    img_size = 384
    data_transform = transforms.Compose([transforms.ToTensor(),
                                   #transforms.Resize(448),
                                   transforms.CenterCrop(img_size),
                                   transforms.Normalize(li, li)
                                   ])

    # create model
    model = create_model(num_classes=3).to(device)
    # load model weights
    model_weight_path = r"F:\BaiduNetdiskWorkspace\knee\SAG\weightsSAG\model-250.pth"
    model.load_state_dict(torch.load(model_weight_path, map_location=device))

    model.eval()

    # load image
    image_path = r"G:\N4data\SAG_IW_TSE\right"
    savepath = r"C:\Users\Hongj\Desktop\knee"
    assert os.path.exists(image_path), "file: '{}' dose not exist.".format(image_path)
    list_data0 = pd.DataFrame(columns=["ID", "HighScore",'LowScore','MiddleScore'])
    list_data1 = pd.DataFrame(columns=["ID", "HighScore", 'LowScore', 'MiddleScore'])
    list_data2 = pd.DataFrame(columns=["ID", "HighScore", 'LowScore', 'MiddleScore'])
    for i in os.listdir(image_path):
        img = SimpleITK.ReadImage(os.path.join(image_path,i))
        img = resample_image(img)
        name = i[:7]
        img = SimpleITK.GetArrayFromImage(img)
        img = img.transpose(2, 1, 0)
        img = img.astype(np.float32)
        img = exposure.rescale_intensity(img, out_range="float32")

        # [N, C, H, W]
        img0 = img[:,:,3:15]
        img0 = data_transform(img0)

        # expand batch dimension
        img0 = torch.unsqueeze(img0, dim=0)
        with torch.no_grad():
            pred = torch.squeeze(model(img0.to(device)))
            pred = torch.softmax(pred, dim=0)
            list_newdata0 = pd.DataFrame({"ID": [name], "HighScore": [pred.cpu().detach().numpy()[0]],"LowScore": [pred.cpu().detach().numpy()[1]], "MiddleScore": [pred.cpu().detach().numpy()[2]]})
            list_data0 = list_data0._append(list_newdata0)

        list_data0.to_csv(os.path.join(savepath, "SAGRight0.csv"),encoding="gbk", index=False)

        # [N, C, H, W]
        img1 = img[:, :, 9:21]
        img1 = data_transform(img1)

        # expand batch dimension
        img1 = torch.unsqueeze(img1, dim=0)
        with torch.no_grad():
            pred = torch.squeeze(model(img1.to(device)))
            pred = torch.softmax(pred, dim=0)
            list_newdata1 = pd.DataFrame({"ID": [name], "HighScore": [pred.cpu().detach().numpy()[0]],
                                         "LowScore": [pred.cpu().detach().numpy()[1]],
                                         "MiddleScore": [pred.cpu().detach().numpy()[2]]})
            list_data1 = list_data1._append(list_newdata1)

        list_data1.to_csv(os.path.join(savepath, "SAGRight1.csv"), encoding="gbk", index=False)

        # [N, C, H, W]
        img2 = img[:, :, 15:27]
        img2 = data_transform(img2)

        # expand batch dimension
        img2 = torch.unsqueeze(img2, dim=0)
        with torch.no_grad():
            pred = torch.squeeze(model(img2.to(device)))
            pred = torch.softmax(pred, dim=0)
            list_newdata2 = pd.DataFrame({"ID": [name], "HighScore": [pred.cpu().detach().numpy()[0]],
                                         "LowScore": [pred.cpu().detach().numpy()[1]],
                                         "MiddleScore": [pred.cpu().detach().numpy()[2]]})
            list_data2 = list_data2._append(list_newdata2)

        list_data2.to_csv(os.path.join(savepath, "SAGRight2.csv"), encoding="gbk", index=False)


if __name__ == '__main__':
    main()
