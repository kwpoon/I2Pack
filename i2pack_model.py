from i2pack_model_parts import *

class UNet4(nn.Module): # dual encoder unet cross-correlation with reflectie padding
    def __init__(self, n_classes=64, bilinear=False, obj_in_chan=6):
        super(UNet4, self).__init__()
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc1 = DoubleConv(1, 64)
        self.inc2 = DoubleConv(obj_in_chan, 64)
        self.down11 = Down(64, 128)
        self.down12 = Down(128, 256)
        self.down13 = Down(256, 512)
        self.down21 = Down(64, 128)
        self.down22 = Down(128, 256)
        self.down23 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down14 = Down(512, 1024 // factor)
        self.down24 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(128)
        self.bn3 = nn.BatchNorm2d(256)
        self.bn4 = nn.BatchNorm2d(512)
        self.bn5 = nn.BatchNorm2d(1024 // factor)

        self.outc = OutConv(64, n_classes)
        self.outc3 = OutConv(128, n_classes)
        self.outc2 = OutConv(256, n_classes)

    def forward(self, x):
        xin = x[:,0,:,:].unsqueeze(1)
        x1 = self.inc1(xin)
        x2 = self.down11(x1)
        x3 = self.down12(x2)
        x4 = self.down13(x3)
        x5 = self.down14(x4)

        yin = x[:,1::,:,:]
        y1 = self.inc2(yin)
        y2 = self.down21(y1)
        y3 = self.down22(y2)
        y4 = self.down23(y3)
        y5 = self.down24(y4)
        
        N, C, H, W = y5.shape
        u5 = F.conv2d(input=F.pad(x5, (int(H/2)-1,int(H/2),int(W//2)-1,int(W//2)), "reflect").reshape(1, N*C, H*2-1, W*2-1),\
                weight=y5.reshape(N*C, 1, H, W), groups=N*C).reshape(N, C, H, W)
        u5 = self.bn5(u5)
        N, C, H, W = y4.shape
        u4 = F.conv2d(input=F.pad(x4, (int(H/2)-1,int(H/2),int(W//2)-1,int(W//2)), "reflect").reshape(1, N*C, H*2-1, W*2-1),\
                weight=y4.reshape(N*C, 1, H, W), groups=N*C).reshape(N, C, H, W)
        u4 = self.bn4(u4)
        N, C, H, W = y3.shape
        u3 = F.conv2d(input=F.pad(x3, (int(H/2)-1,int(H/2),int(W//2)-1,int(W//2)), "reflect").reshape(1, N*C, H*2-1, W*2-1),\
                weight=y3.reshape(N*C, 1, H, W), groups=N*C).reshape(N, C, H, W)
        u3 = self.bn3(u3)
        N, C, H, W = y2.shape
        u2 = F.conv2d(input=F.pad(x2, (int(H/2)-1,int(H/2),int(W//2)-1,int(W//2)), "reflect").reshape(1, N*C, H*2-1, W*2-1),\
                weight=y2.reshape(N*C, 1, H, W), groups=N*C).reshape(N, C, H, W)
        u2 = self.bn2(u2)
        N, C, H, W = y1.shape
        u1 = F.conv2d(input=F.pad(x1, (int(H/2)-1,int(H/2),int(W//2)-1,int(W//2)), "reflect").reshape(1, N*C, H*2-1, W*2-1),\
                weight=y1.reshape(N*C, 1, H, W), groups=N*C).reshape(N, C, H, W)
        u1 = self.bn1(u1)

        x = self.up2(u4, u3)
        logits2 = self.outc2(x)

        x = self.up3(x, u2)
        logits3 = self.outc3(x)

        x = self.up4(x, u1)
        logits = self.outc(x)
        return logits, logits3, logits2
