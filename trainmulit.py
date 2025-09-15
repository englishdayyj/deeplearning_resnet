import os
import argparse

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

from my_dataset import MyDataSet
from model import swin_tiny_patch4_window7_224 as create_model
from utils import read_split_data, train_one_epoch, evaluate ,make_test_data

import warnings
import pandas as pd
from torch.utils.data import DataLoader
from prefetch_generator import BackgroundGenerator
from torch.cuda.amp import autocast as autocast
warnings.filterwarnings("ignore")


li = []
for i in range(0,12):
    li.append(0.5)
class DataLoaderX(DataLoader):
    def __iter__(self):
        return BackgroundGenerator(super().__iter__())

def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    listdata = ["A","B","C","D","E"]

    if os.path.exists("./weightsAX") is False:
        os.makedirs("./weightSAX")

    tb_writer = SummaryWriter()

    train_images_path, train_images_label, val_images_path, val_images_label = read_split_data(args.trainlist,args.seed,args.data_path)
    listtest = []
    for ii in listdata:
        if ii in args.trainlist:
            pp = 1
        else:
            listtest.append(ii)

    test1_images_path, test1_images_label = make_test_data(args.data_path,listtest[0])
    #test2_images_path, test2_images_label = make_test_data(args.data_path, listtest[1])

    img_size = 224
    data_transform = {
        "train": transforms.Compose([transforms.ToTensor(),
                                     transforms.RandomRotation(45, expand=True, center=None, fill=0),#左右旋转
                                     transforms.RandomResizedCrop(img_size),
                                     transforms.RandomHorizontalFlip(),
                                     #transforms.RandomVerticalFlip(p=0.5),
                                     transforms.Normalize(li, li)
                                     ]),
        "val": transforms.Compose([transforms.ToTensor(),
                                   #transforms.Resize(int(img_size * 1.143)),
                                   transforms.CenterCrop(img_size),
                                   transforms.Normalize(li, li)
                                   ])}

    # 实例化训练数据集
    train_dataset = MyDataSet(images_path=train_images_path,
                              images_class=train_images_label,
                              transform=data_transform["train"])

    # 实例化验证数据集
    val_dataset = MyDataSet(images_path=val_images_path,
                            images_class=val_images_label,
                            transform=data_transform["val"])

    test1_dataset = MyDataSet(images_path=test1_images_path,
                            images_class=test1_images_label,
                            transform=data_transform["val"])

    #test2_dataset = MyDataSet(images_path=test2_images_path,
                             #images_class=test2_images_label,
                             #transform=data_transform["val"])

    batch_size = args.batch_size
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 16])  # number of workers
    print('Using {} dataloader workers every process'.format(nw))
    train_loader = DataLoaderX(train_dataset,
                               batch_size=batch_size,
                               shuffle=True,
                               pin_memory=True,
                               num_workers=nw,
                               collate_fn=train_dataset.collate_fn)

    val_loader = DataLoaderX(val_dataset,
                             batch_size=batch_size,
                             shuffle=False,
                             pin_memory=True,
                             num_workers=nw,
                             collate_fn=val_dataset.collate_fn)

    test1_loader = DataLoaderX(test1_dataset,
                                batch_size=batch_size,
                                shuffle=False,
                                pin_memory=True,
                                num_workers=nw,
                                collate_fn=test1_dataset.collate_fn)

    #test2_loader = DataLoaderX(test2_dataset,
                             # batch_size=batch_size,
                             # shuffle=False,
                             # pin_memory=True,
                             # num_workers=nw,
                             # collate_fn=test2_dataset.collate_fn)

    model = create_model(num_classes=args.num_classes).to(device)

    if args.weights != "":
        assert os.path.exists(args.weights), "weights file: '{}' not exist.".format(args.weights)
        weights_dict = torch.load(args.weights, map_location=device)["model"]
        # 删除有关分类类别的权重
        for k in list(weights_dict.keys()):
            if "head" in k:
                del weights_dict[k]
        print(model.load_state_dict(weights_dict, strict=False))

    if args.freeze_layers:
        for name, para in model.named_parameters():
            # 除head外，其他权重全部冻结
            if "head" not in name:
                para.requires_grad_(False)
            else:
                print("training {}".format(name))

    pg = [p for p in model.parameters() if p.requires_grad]

    scaler = torch.cuda.amp.GradScaler()

    optimizer = optim.AdamW(pg, lr=args.lr, weight_decay=5E-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=300,
                                                           eta_min=0,
                                                           last_epoch=-1, verbose=False)

    for epoch in range(args.epochs):
        # train
        train_loss, train_acc = train_one_epoch(model=model,
                                                optimizer=optimizer,
                                                data_loader=train_loader,
                                                device=device,
                                                epoch=epoch,
                                                scaler=scaler,
                                                scheduler=scheduler)

        # validate
        val_loss, val_acc = evaluate(model=model,
                                     data_loader=val_loader,
                                     device=device,
                                     epoch=epoch,
                                     part="valid")

        test1_loss, test1_acc = evaluate(model=model,
                                     data_loader=test1_loader,
                                     device=device,
                                     epoch=epoch,
                                     part=listtest[0])

        #test2_loss, test2_acc = evaluate(model=model,
                                       #data_loader=test2_loader,
                                       #device=device,
                                       #epoch=epoch,
                                      # part=listtest[1])

        tags = ["train_loss", "train_acc", "val_loss", "val_acc", "test1_loss", "test1_acc", "learning_rate"]
        tb_writer.add_scalar(tags[0], train_loss, epoch)
        tb_writer.add_scalar(tags[1], train_acc, epoch)
        tb_writer.add_scalar(tags[2], val_loss, epoch)
        tb_writer.add_scalar(tags[3], val_acc, epoch)
        tb_writer.add_scalar(tags[4], test1_loss, epoch)
        tb_writer.add_scalar(tags[5], test1_acc, epoch)
       # tb_writer.add_scalar(tags[6], test2_loss, epoch)
        #tb_writer.add_scalar(tags[7], test2_acc, epoch)
        tb_writer.add_scalar(tags[6], optimizer.param_groups[0]["lr"], epoch)

        #torch.save(model.state_dict(), "./weightsAX/model-{}.pth".format(epoch))
    return train_acc,val_acc,test1_acc,test2_acc


if __name__ == '__main__':
    listtrain =[["A","B","C","E"]]# [["A", "B", "C"], ["A", "B", "D"], ["A", "B", "E"]
        #, ["A", "C", "D"], ["A", "C", "E"], ["A", "D", "E"]
        #, ["B", "C", "D"], ["B", "C", "E"], ["B", "D", "E"], ["C", "D", "E"]]

    bestpart = pd.DataFrame()
    savepath =r"F:\BaiduNetdiskWorkspace\knee\AX"
    for trainlist in listtrain:
        for seed in range(1,2,1):
            parser = argparse.ArgumentParser()
            parser.add_argument('--trainlist', default=trainlist)
            parser.add_argument('--seed', default=seed)

            parser.add_argument('--num_classes', type=int, default=2)
            parser.add_argument('--epochs', type=int, default=100)
            parser.add_argument('--batch-size', type=int, default=64)
            parser.add_argument('--lr', type=float, default=0.000015)

            # 数据集所在根目录
            # https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz
            parser.add_argument('--data-path', type=str,
                                default=r"G:\data12T4\COR")

            # 预训练权重路径，如果不想载入就设置为空字符
            parser.add_argument('--weights', type=str,
                                default=r"F:/BaiduNetdiskWorkspace/knee/AX/swin_tiny_patch4_window7_224.pth",
                                help='initial weights path')
            # 是否冻结权重
            parser.add_argument('--freeze-layers', type=bool, default=False)
            parser.add_argument('--device', default='cuda:0', help='device id (i.e. 0 or 0,1 or cpu)')
            opt = parser.parse_args()
            train_acc, val_acc, test1_acc, test2_acc = main(opt)
            list_newdata0 = pd.DataFrame({"traindata": [trainlist],
                                          "Seed": [seed],
                                          "train_acc": [train_acc],
                                          "val_acc": [val_acc],
                                          "test1_acc": [test1_acc],
                                          "test2_acc": [test2_acc]})
            bestpart = bestpart._append(list_newdata0)
            bestpart.to_csv(os.path.join(savepath, "CORpart.csv"), encoding="gbk", index=False)
































