from __future__ import print_function
from __future__ import division
import torch
import torch.nn.functional as F
import torch.nn as nn
import torchvision
import time
import copy
from evaluate import fx_calc_map_label, fx_calc_map_multilabel
import numpy as np
from matplotlib import pyplot as plt
import scipy.io as sio
from utils import *
from load_data import MINISTDataSet, ModelNetDataSet
print("PyTorch Version: ", torch.__version__)
print("Torchvision Version: ", torchvision.__version__)

def calc_label_sim(label_1, label_2):
    Sim = label_1.float().mm(label_2.float().t()) 
    return Sim

def train_model(model, emb, data_loaders, optimizer, input_data_par, logger, configs):
    num_epochs = configs.MAX_EPOCH
    img_train, pt_train, label_noisy, label_train = input_data_par['img_train'], input_data_par['pt_train'], input_data_par['label_noisy'], input_data_par['label_train']
    since = time.time()
    test_img_acc_history = []
    test_txt_acc_history = []
    epoch_loss_history =[]

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    clean_indexs = []
    noisy_indexs = []
    MAPI2T_list, MAPT2I_list = [], []
    step1_counts_list, correct_amp_list, wrong_amp_list = [], [], []
    clean_indexs = torch.tensor(clean_indexs, requires_grad=False).cuda()
    noisy_indexs = torch.tensor(noisy_indexs, requires_grad=False).cuda()
    W = torch.Tensor(configs.output_dim, configs.output_dim)
    W = torch.nn.init.orthogonal_(W, gain=1)[:, 0: configs.data_class]
    W = torch.tensor(W.T, requires_grad=False).cuda()
    
    isclean = None
    for epoch in range(configs.warm_up_epochs):
        epoch_loss = warm_up_epoch(model, W, optimizer, data_loaders['train'], configs)
        img2txt, txt2img = test_mnist(model, data_loaders['test']) if configs.dataset == '3D_MNIST' else test_modelnet(model, data_loaders['test'])
        print('Warm up stage: Epoch {%d}/{%d} / Loss: %.4f Img2Txt: %.4f  Txt2Img: %.4f  lr: %g'%(epoch+1, configs.warm_up_epochs, epoch_loss, img2txt, txt2img, optimizer.param_groups[0]['lr']))
        print()
    for epoch in range(num_epochs):
        print('Epoch {}/{}'.format(epoch+1, num_epochs))
        print('-' * 20)
        clean_ids, noisy_ids, step1_counts, correct_amp, wrong_amp = divide_sample(model, epoch, data_loaders['train'], W, configs)
        step1_counts_list.append(step1_counts)
        correct_amp_list.append(correct_amp)
        wrong_amp_list.append(wrong_amp)
        if len(clean_ids) > 1:
            clean_dataset = MINISTDataSet(img_train[clean_ids], pt_train[clean_ids], label_noisy[clean_ids], label_train[clean_ids], partition='train') if configs.dataset=='3D_MNIST' \
            else ModelNetDataSet( [img_train[i] for i in clean_ids.tolist()], pt_train[clean_ids], label_noisy[clean_ids], label_train[clean_ids], partition='train')
            clean_loader = torch.utils.data.DataLoader(clean_dataset, batch_size=configs.batch_size, shuffle=True)
            epoch_loss, W = train_clean(model, epoch + 1, W, optimizer, clean_loader, configs)
        # if len(noisy_ids) > 1 and configs.train_noisy:
        #     noisy_dataset = MINISTDataSet(img_train[noisy_ids], pt_train[noisy_ids], label_noisy[noisy_ids], label_train[noisy_ids], partition='train') if configs.dataset=='3D_MNIST' \
        #     else ModelNetDataSet([img_train[i] for i in noisy_ids.tolist()], pt_train[noisy_ids], label_noisy[noisy_ids], label_train[noisy_ids], partition='train')
        #     noisy_loader = torch.utils.data.DataLoader(noisy_dataset, batch_size=configs.batch_size, shuffle=True)
        #     epoch_loss, W = train_noisy(model, W, optimizer, noisy_loader, configs)
        img2txt, txt2img = test_mnist(model, data_loaders['test']) if configs.dataset == '3D_MNIST' else test_modelnet(model, data_loaders['test'])
        MAPI2T_list.append(img2txt)
        MAPT2I_list.append(txt2img)
        print('Training stage: Epoch {%d}/{%d} / Loss: %.4f Img2Txt: %.4f  Txt2Img: %.4f  lr: %g'%(epoch+1, num_epochs, epoch_loss, img2txt, txt2img, optimizer.param_groups[0]['lr']))
        # if torch.isnan(epoch_loss):
        #     break

    #         # deep copy the model
        if (img2txt + txt2img) / 2. > best_acc:
                best_W = W.detach().cpu().numpy()
                best_acc = (img2txt + txt2img) / 2.
                best_model_wts = copy.deepcopy(model.state_dict())
                test_img_acc_history.append(img2txt)
                test_txt_acc_history.append(txt2img)
                epoch_loss_history.append(epoch_loss)
                best_epoch = epoch+1
        print()
    time_elapsed = time.time() - since
    print('Training complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
    print('Last average ACC: {:4f}  Best average ACC: {:4f} in epoch {}'.format((img2txt + txt2img) / 2., best_acc, best_epoch))
    logger.info('Last average ACC: {:4f}  Best average ACC: {:4f} in epoch {}'.format((img2txt + txt2img) / 2., best_acc, best_epoch))
    # load best model weights
    model.load_state_dict(best_model_wts)
    return model, MAPI2T_list, MAPT2I_list, best_W, step1_counts_list, correct_amp_list, wrong_amp_list
