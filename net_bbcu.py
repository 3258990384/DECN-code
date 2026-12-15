# This file is not part of the original code.
import torch
import torch.nn as nn
from BBCU.quant_convs_bbcu import *
import torch.nn.init as init

class JNet(torch.nn.Module):
    def __init__(self, num=64):
        super().__init__()
        self.conv1 = torch.nn.Sequential(
            torch.nn.ReflectionPad2d(1),
            torch.nn.Conv2d(3, num, 3, 1, 0),
            torch.nn.InstanceNorm2d(num),
            torch.nn.ReLU()
        )
        self.conv2 = torch.nn.Sequential(
            torch.nn.ReflectionPad2d(1),
            torch.nn.Conv2d(num, num, 3, 1, 0),
            torch.nn.InstanceNorm2d(num),
            torch.nn.ReLU()
        )
        self.conv3 = torch.nn.Sequential(
            torch.nn.ReflectionPad2d(1),
            torch.nn.Conv2d(num, num, 3, 1, 0),
            torch.nn.InstanceNorm2d(num),
            torch.nn.ReLU()
        )
        self.conv4 = torch.nn.Sequential(
            torch.nn.ReflectionPad2d(1),
            torch.nn.Conv2d(num, num, 3, 1, 0),
            torch.nn.InstanceNorm2d(num),
            torch.nn.ReLU()
        )
        self.final = torch.nn.Sequential(
            torch.nn.Conv2d(num, 3, 1, 1, 0),
            torch.nn.Sigmoid()
        )

    def forward(self, data):
        data = self.conv1(data)
        data = self.conv2(data)
        data = self.conv3(data)
        data = self.conv4(data)
        data1 = self.final(data)
        return data1
        
# class BBCUNet(torch.nn.Module):
#     def __init__(self,num = 64):
#         super().__init__()
#         self.conv1 = torch.nn.Sequential(
#             torch.nn.ReflectionPad2d(1),
#             torch.nn.Conv2d(3, num, 3, 1, 0),
#             torch.nn.InstanceNorm2d(num),
#             torch.nn.ReLU()
#         )
#         self.conv2 = BinaryConv2d(num,num,3)
#         self.conv3 = BinaryConv2d(num,num,3)
#         self.conv4 = BinaryConv2d(num,num,3)
#         self.final = torch.nn.Sequential(
#             torch.nn.Conv2d(num, 3, 1, 1, 0),
#             torch.nn.Sigmoid()
#         )

#     def forward(self, data):
#         data = self.conv1(data)
#         data = self.conv2(data)
#         data = self.conv3(data)
#         data = self.conv4(data)
#         data1 = self.final(data)
#         return data1

class BBCUNet(torch.nn.Module):
    def __init__(self,num = 64):
        super().__init__()
        self.conv1 = torch.nn.Sequential(
            # torch.nn.ReflectionPad2d(1),
            torch.nn.Conv2d(3, num, 3, 1, 1),
            torch.nn.InstanceNorm2d(num),
            torch.nn.ReLU()
        )
        self.conv2 = BinaryConv2d(num,num,3)
        self.conv3 = BinaryConv2d(num,num,3)
        self.conv4 = BinaryConv2d(num,num,3)
        self.final = torch.nn.Sequential(
            torch.nn.Conv2d(num, 3, 1, 1, 0),
            torch.nn.Sigmoid()
        )
    def forward(self, data):
        data = self.conv1(data)
        data = self.conv2(data)
        data = self.conv3(data)
        data = self.conv4(data)
        data1 = self.final(data)
        return data1

class BBCUNet2(torch.nn.Module):
    def __init__(self,num = 64):
        super().__init__()
        self.conv1 = torch.nn.Sequential(
            # torch.nn.ReflectionPad2d(1),
            torch.nn.Conv2d(3, num, 3, 1, 1),
            torch.nn.InstanceNorm2d(num),
            torch.nn.ReLU()
        )
        self.conv2 = BinaryConv2d(num,num,3)
        self.conv3 = BinaryConv2d(num,num,3)
        self.conv4 = BinaryConv2d(num,num,3)
        self.final = torch.nn.Sequential(
            torch.nn.Conv2d(num, 3, 1, 1, 0),
            torch.nn.Sigmoid()
            # torch.nn.Tanh()
        )
    def forward(self, data):
        data = self.conv1(data)
        data = self.conv2(data)
        data = self.conv3(data)
        data = self.conv4(data)
        data1 = self.final(data)
        # data1 = torch.exp(data1)
        return data1

# class BBCUAll(torch.nn.Module):
#     def __init__(self,num = 64):
#         super().__init__()
#         self.conv1 = torch.nn.Sequential(
#             # torch.nn.ReflectionPad2d(1),
#             HardBinaryConv(3,num,3),
#             torch.nn.InstanceNorm2d(num),
#             torch.nn.ReLU()
#         )
#         self.conv2 = BinaryConv2d(num,num,3)
#         self.conv3 = BinaryConv2d(num,num,3)
#         self.conv4 = BinaryConv2d(num,num,3)
#         self.final = torch.nn.Sequential(
#             HardBinaryConv(num,3,3),
#             torch.nn.Sigmoid()
#         )
#     def forward(self, data):
#         data = self.conv1(data)
#         data = self.conv2(data)
#         data = self.conv3(data)
#         data = self.conv4(data)
#         data1 = self.final(data)
#         return data1

from thop import profile

import numpy as np
if __name__ == '__main__':
	net = JNet(64).to("cuda" if torch.cuda.is_available() else "cpu")
	input = torch.randn(1, 3, 256, 256).to("cuda" if torch.cuda.is_available() else "cpu")
	macs, _ = profile(net, inputs=(input,))
	total = sum([param.nelement() for param in net.parameters()])
	print('Macs = ' + str(macs/1000**3) + 'G')
	print('Params = ' + str(total/1e6) + 'M')
	print(net(input).shape)

    # input = torch.randn(4, 3, 256, 256).to("cuda" if torch.cuda.is_available() else "cpu")
    # conv = BBCUAll().cuda()
    # out = conv(input)
    # print(out.shape)