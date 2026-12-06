import torch
import torch.nn as nn


class BinarizeF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return input.sign()

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        grad_input.masked_fill_(input.ge(1) | input.le(-1), 0)
        return grad_input


class BinaryConv1d_baw(nn.Conv1d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False):
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)

    def forward(self, input):
        a = input
        w = self.weight
        ba = BinarizeF.apply(a)
        bw = BinarizeF.apply(w)

        out = torch.nn.functional.conv1d(input=ba, weight=bw, bias=None, stride=self.stride,
                       padding=self.padding, dilation=self.dilation, groups=self.groups)
        return out


class Bn_bin_conv_pool_block_baw(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, padding_value, pool_size, pool_stride):
        super().__init__()
        self.pad = nn.ConstantPad1d(padding=padding, value=padding_value)
        self.conv = BinaryConv1d_baw(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=0, bias=False)
        self.pool = nn.MaxPool1d(kernel_size=pool_size, stride=pool_stride)
        self.prelu = nn.PReLU()
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, I):
        I = self.pad(I)
        I = self.conv(I)
        I = self.pool(I)
        I = self.prelu(I)
        I = self.bn(I)
        return I


class ECG_XNOR_Full_Bin_BinaryInput(nn.Module):
    """
    TRUE LP (Low Power) model with binary inputs
    """
    def __init__(self, block1, block2, block3, block4, block5, block6, block7, device):
        super(ECG_XNOR_Full_Bin_BinaryInput, self).__init__()
        self.name = 'Full_Bin_BinaryInput_ECG'
        self.device = device

        self.block1 = Bn_bin_conv_pool_block_baw(*block1)
        self.block2 = Bn_bin_conv_pool_block_baw(*block2)
        self.block3 = Bn_bin_conv_pool_block_baw(*block3)
        self.block4 = Bn_bin_conv_pool_block_baw(*block4)

        self.is_block5 = False
        self.is_block6 = False
        self.is_block7 = False

        if block5 is not None:
            self.block5 = Bn_bin_conv_pool_block_baw(*block5)
            self.is_block5 = True
        if block6 is not None:
            self.block6 = Bn_bin_conv_pool_block_baw(*block6)
            self.is_block6 = True
        if block7 is not None:
            self.block7 = Bn_bin_conv_pool_block_baw(*block7)
            self.is_block7 = True

        self.dropout0 = nn.Dropout(p=0.5)

    def forward(self, batch_data):
        # Key difference: Input is ALREADY binarized in dataset_binary.py preprocessing
        # OR we binarize it here for LP model
        batch_data = batch_data.clone().detach().requires_grad_(True).to(self.device)

        # THIS IS THE KEY: Binarize input for LP model
        batch_data = BinarizeF.apply(batch_data)

        batch_data = self.block1(batch_data)
        batch_data = self.block2(batch_data)
        batch_data = self.block3(batch_data)
        batch_data = self.block4(batch_data)

        if self.is_block5:
            batch_data = self.block5(batch_data)
        if self.is_block6:
            batch_data = self.block6(batch_data)
        if self.is_block7:
            batch_data = self.block7(batch_data)

        batch_data = self.dropout0(batch_data)
        batch_data = batch_data.mean(dim=2)  # Global Sum Pooling (GSP)

        return batch_data
