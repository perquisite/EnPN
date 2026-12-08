import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import torch
import numpy as np
class Embedding(torch.nn.Module):
        def __init__(self, data_class, output_dim):
            super(Embedding, self).__init__()
            mid_num1 = 4096
            mid_num2 = 4096
            self.fc1 = nn.Linear(data_class, mid_num1)
            self.fc2 = nn.Linear(mid_num1, mid_num2)
            self.Embedding = nn.Linear(mid_num2, output_dim)
            nn.init.uniform_( self.Embedding.weight, -1. / np.sqrt(np.float32(data_class)), 1. / np.sqrt(np.float32(data_class)) )

        def forward(self, x):
            out1 = F.relu(self.fc1(x))
            out2 = F.relu(self.fc2(out1))

            out3 = self.Embedding(out2)
            norm = torch.norm(out3, p=2, dim=1, keepdim=True)
            out3 = out3 / norm
            return  out3

class VGGNet(nn.Module):
    def __init__(self):
        """Select conv1_1 ~ conv5_1 activation maps."""
        super(VGGNet, self).__init__()
        self.vgg = models.vgg19_bn(pretrained=True)
        self.vgg_features = self.vgg.features
        self.fc_features = nn.Sequential(*list(self.vgg.classifier.children())[:-2])

    def forward(self, x):
        """Extract multiple convolutional feature maps."""
        features = self.vgg_features(x).view(x.shape[0], -1)
        features = self.fc_features(features)
        return features


class ImgNN(nn.Module):
    """Network to learn image representations"""
    def __init__(self, output_dim=20, tanh = True):
        super(ImgNN, self).__init__()
        self.conv1 = nn.Conv2d(1,96,kernel_size=3,stride=1,padding=1)
        self.pool = nn.MaxPool2d(2,2)
        self.conv2 = nn.Conv2d(96,64,kernel_size=3,stride=1,padding=1)
        input_dim = 64*7*7
        mid_num1 = 4096
        mid_num2 = 4096
        self.tanh = tanh
        self.fc1 = nn.Linear(input_dim, mid_num1)
        self.fc2 = nn.Linear(mid_num1, mid_num2)

        self.fc3 = nn.Linear(mid_num2, output_dim, bias=False)
        nn.init.uniform_( self.fc3.weight, -1. / np.sqrt(np.float32(input_dim)), 1. / np.sqrt(np.float32(input_dim)) )


    def forward(self, x):
        x= x.unsqueeze(1)
        x = x.float()
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7* 7)

        out1 = F.relu(self.fc1(x))
        out2 = F.relu(self.fc2(out1))

        out3 = self.fc3(out2)
        norm = torch.norm(out3, p=2, dim=1, keepdim=True) + 1e-8
        out3 = out3 / norm

        return  out3


class ResNet_Img(nn.Module):
    """Network to learn image representations"""
    def __init__(self, output_dim=20, tanh = True):
        super(ResNet_Img, self).__init__()
        mid_num1 = 1024
        mid_num2 = 1024
        resnet18 = models.resnet18(pretrained=True)
        resnet18 = list(resnet18.children())[:-1]
        self.img_net = nn.Sequential(*resnet18)
        self.tanh = tanh
        input_dim = 512
        self.fc1 = nn.Linear(input_dim, mid_num1)
        self.fc2 = nn.Linear(mid_num1, mid_num2)

        self.fc3 = nn.Linear(mid_num2, output_dim, bias=False)
        nn.init.uniform_( self.fc3.weight, -1. / np.sqrt(np.float32(input_dim)), 1. / np.sqrt(np.float32(input_dim)) )


    def forward(self, img, img_v):
        img_feat = self.img_net(img)
        img_feat_v = self.img_net(img_v)
        img_feat = img_feat.squeeze(3)
        img_feat = img_feat.squeeze(2)
        img_feat_v = img_feat_v.squeeze(3)
        img_feat_v = img_feat_v.squeeze(2)
        x = 0.5*(img_feat+img_feat_v)

        out1 = F.relu(self.fc1(x))
        out2 = F.relu(self.fc2(out1))

        out3 = self.fc3(out2)
        norm = torch.norm(out3, p=2, dim=1, keepdim=True) + 1e-8
        out3 = out3 / norm

        return  out3


class TextNN(nn.Module):
    """Network to learn text representations"""
    def __init__(self, input_dim=28*28, output_dim=20, tanh = True):
        super(TextNN, self).__init__()
        mid_num1 = 4096
        mid_num2 = 4096
        self.tanh = tanh
        self.fc1 = nn.Linear(input_dim, mid_num1)
        self.fc2 = nn.Linear(mid_num1, mid_num2)

        self.fc3 = nn.Linear(mid_num2, output_dim, bias=False)
        nn.init.uniform_( self.fc3.weight, -1. / np.sqrt(np.float32(input_dim)), 1. / np.sqrt(np.float32(input_dim)) )


    def forward(self, x):
        out1 = F.relu(self.fc1(x))
        out2 = F.relu(self.fc2(out1))
        out3 = self.fc3(out2)
        norm = torch.norm(out3, p=2, dim=1, keepdim=True) + 1e-8
        out3 = out3 / norm

        return  out3


class IDCM_NN(nn.Module):
    """Network to learn text representations"""
    def __init__(self, text_input_dim=1024, output_dim =1024, num_class=10, tanh = True, dataset='3D_MNIST', drop=True, p=0.2):
        super(IDCM_NN, self).__init__()
        self.dataset = dataset
        self.img_net = ImgNN(output_dim = output_dim, tanh = tanh) if dataset == '3D_MNIST' else ResNet_Img(output_dim = output_dim, tanh = tanh)
        self.text_net = TextNN(text_input_dim, output_dim = output_dim, tanh = tanh)
        self.drop = drop
        self.p = p
        # W = torch.Tensor(output_dim, output_dim)
        # self.W = torch.nn.init.orthogonal_(W, gain=1)[:, 0: num_class]
        # self.W = self.W.clone().detach().cuda()
        # self.W.requires_grad=False

    def forward(self, imgfea=None, textfea=None, img=None, img_v=None):
        view1_feature = self.img_net(imgfea) if self.dataset == '3D_MNIST' else self.img_net(img, img_v)
        view2_feature = self.text_net(textfea)
        if self.drop:
            view1_feature = F.dropout(view1_feature, p=self.p, training=self.training)
            view2_feature = F.dropout(view2_feature, p=self.p, training=self.training)

        # view1_predict = F.softmax(view1_feature.view([view1_feature.shape[0], -1]).mm(self.W), dim=1)
        # view2_predict = F.softmax(view2_feature.view([view2_feature.shape[0], -1]).mm(self.W), dim=1)

        return view1_feature, view2_feature
    def reset_parameters(self):
        for layer in self.img_net.children():
            layer.reset_parameters()
        for layer in self.text_net.children():
            layer.reset_parameters()

