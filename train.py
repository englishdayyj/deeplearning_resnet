import os
import argparse

import pandas as pd
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

from my_dataset import MyDataSet
from model import resnet50 as create_model
from utils import read_split_data, train_one_epoch, evaluate ,make_test_data,create_lr_scheduler

import warnings
from torch.cuda.amp import autocast as autocast
warnings.filterwarnings("ignore")


li = []
for i in range(0,3):
    li.append(0.5)
def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if os.path.exists("./weights") is False:
        os.makedirs("./weights")

    tb_writer = SummaryWriter()

    train_images_path, train_images_label, val_images_path, val_images_label = read_split_data(args.data_path,args.seed,thetest=args.thetest)
    test_images_path, test_images_label = make_test_data(args.data_path,args.thetest)
    #testB_images_path, testB_images_label = make_test_data(args.data_path, thetest[1])

    img_size = 224
    data_transform = {
         "train": transforms.Compose([transforms.ToTensor(),
                                     transforms.Resize(256),
                                     transforms.RandomResizedCrop(img_size),
                                     transforms.RandomRotation(45, expand=True, center=None, fill=0),  # 左右旋转
                                     transforms.CenterCrop(img_size),
                                     transforms.ColorJitter(contrast=[0.35, 0.65]),
                                     #transforms.ColorJitter(brightness=[0.01, 0.05]),
                                     #transforms.Resize(256),
                                     transforms.RandomHorizontalFlip(),
                                     transforms.RandomVerticalFlip(p=0.5),
                                     #transforms.CenterCrop(img_size),
                                     transforms.Normalize(li, li)
                                     ]),
        "val": transforms.Compose([transforms.ToTensor(),
                                   transforms.Resize(256),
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

    test_dataset = MyDataSet(images_path=test_images_path,
                            images_class=test_images_label,
                            transform=data_transform["val"])

    #testB_dataset = MyDataSet(images_path=testB_images_path,
                             #images_class=testB_images_label,
                             #transform=data_transform["val"])

    batch_size = args.batch_size
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 16])  # number of workers
    print('Using {} dataloader workers every process'.format(nw))
    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=batch_size,
                                               shuffle=True,
                                               pin_memory=True,
                                               num_workers=nw,
                                               collate_fn=train_dataset.collate_fn)

    val_loader = torch.utils.data.DataLoader(val_dataset,
                                             batch_size=batch_size,
                                             shuffle=False,
                                             pin_memory=True,
                                             num_workers=nw,
                                             collate_fn=val_dataset.collate_fn)

    test_loader = torch.utils.data.DataLoader(test_dataset,
                                             batch_size=batch_size,
                                             shuffle=False,
                                             pin_memory=True,
                                             num_workers=nw,
                                             collate_fn=test_dataset.collate_fn)

    #testB_loader = torch.utils.data.DataLoader(testB_dataset,
                                              #batch_size=batch_size,
                                              #shuffle=False,
                                              #pin_memory=True,
                                              #num_workers=nw,
                                              #collate_fn=testB_dataset.collate_fn)

    model = create_model(num_classes=2).to(device)

    model.load_state_dict(torch.load(args.weights, map_location='cpu'))
    # for param in net.parameters():
    #     param.requires_grad = False

    # change fc layer structure
    in_channel = model.fc.in_features
    model.fc = torch.nn.Linear(in_channel, args.num_classes)
    model.to(device)

    pg = [p for p in model.parameters() if p.requires_grad]

    scaler = torch.cuda.amp.GradScaler()

    optimizer = optim.AdamW(pg, lr=args.lr, weight_decay=8E-2)#8E-2
    scheduler = create_lr_scheduler(optimizer, len(train_loader), args.epochs,warmup=True, warmup_epochs=1)
    for epoch in range(args.epochs):
        # train
        train_loss, train_acc, train_AUC = train_one_epoch(model=model,
                                                optimizer=optimizer,
                                                data_loader=train_loader,
                                                device=device,
                                                epoch=epoch,
                                                scaler=scaler,
                                                scheduler=scheduler)

        # validate
        val_loss, val_acc,val_AUC = evaluate(model=model,
                                     data_loader=val_loader,
                                     device=device,
                                     epoch=epoch,
                                     part="valid")

        test_loss, test_acc,test_AUC = evaluate(model=model,
                                     data_loader=test_loader,
                                     device=device,
                                     epoch=epoch,
                                     part="test")

        #testB_loss, testB_acc,testB_AUC= evaluate(model=model,
                                       #data_loader=testB_loader,
                                       #device=device,
                                       #epoch=epoch,
                                       #part="testE")

        tags = ["train_loss", "train_acc", "train_AUC", "val_loss", "val_acc", "val_AUC", "test_loss", "test_acc","test_AUC", "learning_rate"]#, "testB_loss", "testB_acc","testB_AUC"
        tb_writer.add_scalar(tags[0], train_loss, epoch)
        tb_writer.add_scalar(tags[1], train_acc, epoch)
        tb_writer.add_scalar(tags[2], train_AUC, epoch)
        tb_writer.add_scalar(tags[3], val_loss, epoch)
        tb_writer.add_scalar(tags[4], val_acc, epoch)
        tb_writer.add_scalar(tags[5], val_AUC, epoch)
        tb_writer.add_scalar(tags[6], test_loss, epoch)
        tb_writer.add_scalar(tags[7], test_acc, epoch)
        tb_writer.add_scalar(tags[8], test_AUC, epoch)
        #tb_writer.add_scalar(tags[9], testB_loss, epoch)
        #tb_writer.add_scalar(tags[10], testB_acc, epoch)
        #tb_writer.add_scalar(tags[11], testB_AUC, epoch)
        tb_writer.add_scalar(tags[9], optimizer.param_groups[0]["lr"], epoch)

        if val_AUC > 0.7  and test_AUC > 0.7:
            torch.save(model.state_dict(),
                   "./weights/model-{},valauc{:.3f},testauc{:.3f}.pth".format(epoch,
                                                                                 val_AUC,
                                                                                 test_AUC))
        print("Eopch{}, trainAUC: {:.3f}, validAUC: {:.3f}, test AUC: {:.3f}".format(epoch,train_AUC,val_AUC,test_AUC))
    return train_AUC,val_AUC,test_AUC

if __name__ == '__main__':
    datalist=pd.DataFrame()
    telist = [["GX"],["SX"],["YN"],["ZL"]]
    for hh in range(0,10000,1):
        for thetest in telist:
            for lr in [0.00005]:
                parser = argparse.ArgumentParser()
                parser.add_argument('--num_classes', type=int, default=2)
                parser.add_argument('--epochs', type=int, default=10)
                parser.add_argument('--batch-size', type=int, default=64)
                parser.add_argument('--lr', type=float, default=lr)
                parser.add_argument('--seed', type=float, default=hh)
                parser.add_argument('--thetest', type=float, default=thetest)

                # 数据集所在根目录
                # https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz
                parser.add_argument('--data-path', type=str,
                                    default=r"/home/dell/桌面/newdata")

                # 预训练权重路径，如果不想载入就设置为空字符
                parser.add_argument('--weights', type=str, default=r"./MODEL.pth",
                                    help='initial weights path')
                # 是否冻结权重
                parser.add_argument('--freeze-layers', type=bool, default=False)
                parser.add_argument('--device', default='cuda:0', help='device id (i.e. 0 or 0,1 or cpu)')

                opt = parser.parse_args()

                train_AUC,val_AUC,test_AUC= main(opt)
                newlist = pd.DataFrame({"lr":[lr],
                                        "thetest":[thetest],
                                        "seed":[hh],
                                        "train_AUC":[train_AUC],
                                        "val_AUC":[val_AUC],
                                        "test_AUC":[test_AUC],
                                        })#"testB_AUC":[testB_AUC]

                datalist = pd.concat([datalist,newlist],axis=0)
                datalist.to_csv("./result.csv", encoding='gbk', index=False)


































