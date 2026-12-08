import torch
# torch.manual_seed(seed)
# torch.cuda.manual_seed(seed)
# torch.cuda.manual_seed_all(seed)

from datetime import datetime
import torch.optim as optim
import matplotlib.pyplot as plt
from model import IDCM_NN, Embedding
from train_model import train_model
from load_data import get_loader, noise_result_path
from evaluate import  fx_calc_map_multilabel
import scipy.io as sio
from to_seed import to_seed
import os
import numpy as np
import logging
######################################################################
# Start running
import argparse
# Training settings
parser = argparse.ArgumentParser(description='dorefa-net implementation')
def str2bool(str):
    return True if str.lower() == 'true' else False
#########################
#### data parameters ####
#########################
parser.add_argument("--dataset", type=str, default="3D_MNIST") # 3D_MNIST ModelNet10 ModelNet40
parser.add_argument("--seed", type=int, default=2) # 2
parser.add_argument("--alpha", type=float, default=0.1) #
parser.add_argument("--beta", type=float, default=0.1) #
parser.add_argument("--a", type=float, default=0.2) #
parser.add_argument("--threshold_energy", type=float, default=0.2) #threshold
parser.add_argument("--threshold_margin", type=float, default=0.5) #threshold
parser.add_argument("--warm_up_epochs", type=int, default=5) #turning point
parser.add_argument("--imbalance_ratio_threshold", type=float, default=4.0) #imbalance_ratio_threshold
parser.add_argument("--margin", type=float, default=1.0) #margin


parser.add_argument("--lamda", type=float, default=1) # LS
parser.add_argument("--MAX_EPOCH", type=int, default=200) # 100
parser.add_argument("--batch_size", type=int, default=1024)
parser.add_argument("--output_dim", type=int, default=512)
parser.add_argument("--lr", type=float, default=1e-4) #learning rate
parser.add_argument("--noisy_ratio", type=float, default=0.6) #0.2 0.4 0.6 0.8
parser.add_argument("--noise_mode", type=str, default="sym", choices=["sym", "asym", "idn"])
parser.add_argument("--noise_seed", type=int, default=1, help="Shared label-noise seed, independent of the training seed")
parser.add_argument("--tau", type=float, default=1.0) #temperature

parser.add_argument("--GPU", type=int, default=0)
parser.add_argument("--drop", type=str2bool, default=True) # dropout
parser.add_argument("--p", type=float, default=0.2)
parser.add_argument('--train_noisy',  type=str2bool, default='False')# Train noisy samples
parser.add_argument('--clean_sample_amplification',  type=str2bool, default='True')# Enable clean-sample amplification

parser.add_argument('--logging', type=str, default='test')  #
parser.add_argument('--Avg_MAP_data_save', type=str2bool, default='False')
parser.add_argument('--CSA_save', type=str2bool, default='False')
parser.add_argument('--test_features_save', type=str2bool, default='False')
parser.add_argument('--energy_plot', type=str2bool, default='False')
args = parser.parse_args()
print(args)


logger_name = args.logging if args.logging else args.dataset
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler('logging/' + logger_name + '.log'),
                              logging.StreamHandler()])
logger = logging.getLogger(__name__)


os.environ["CUDA_VISIBLE_DEVICES"] = str(args.GPU)

if __name__ == '__main__':
    logger.info('Noise ratio: ' + str(args.noisy_ratio))
    logger.info(args)
    # environmental setting: setting the following parameters based on your experimental environment.
    dataset = args.dataset # IAPR MIRFlickr nuswide mscoco
    seed = args.seed
    to_seed(seed)
    # data parameters
    batch_size = args.batch_size
    output_dim = args.output_dim
    lr = args.lr
    weight_decay = 0
    noisy_ratio = args.noisy_ratio 
    noise_mode = args.noise_mode # sym asym
    print('...Data loading is beginning...')
    print('The noise_radio is: ', noisy_ratio)

    data_loader, input_data_par = get_loader(dataset, batch_size, noisy_ratio, noise_mode, noise_seed=args.noise_seed)

    print('...Data loading is completed...')
    args.data_class = input_data_par['num_class']
    warm_up_epoch = args.warm_up_epochs
    
    model_ft = IDCM_NN(text_input_dim=input_data_par['pt_dim'],output_dim=output_dim, num_class=input_data_par['num_class'], dataset=dataset, drop=args.drop, p=args.p).cuda()
    params_to_update = list(model_ft.parameters())
    emb = Embedding(args.data_class, args.output_dim).cuda()
    # Observe that all parameters are being optimized
    optimizer = optim.Adam([{'params': emb.parameters(), 'lr': args.lr},
                            {'params': model_ft.parameters(), 'lr': args.lr}]
                           )
    print('...Training is beginning...')
    # Train and evaluate
    model_ft, MAPI2T_list, MAPT2I_list, W, step1_counts_list, correct_amp_list, wrong_amp_list = train_model(model_ft, emb, data_loader, optimizer, input_data_par, logger, args)
    print('...Training is completed...')
    
    print('...Evaluation on testing data...')
    model_ft.eval()
    if dataset == '3D_MNIST':
        view1_feature, view2_feature = model_ft(torch.tensor(input_data_par['img_test']).float().cuda(), torch.tensor(input_data_par['pt_test']).float().cuda())
        label = input_data_par['label_test']
        view1_feature = view1_feature.detach().cpu().numpy()
        view2_feature = view2_feature.detach().cpu().numpy()
    else:
        t_imgs, t_txts, t_labels = [], [], []
        with torch.no_grad():
            for imgs, imgs_v, txts, labels, ori_labels, index in data_loader['test']:
                if torch.cuda.is_available():
                        imgs = imgs.cuda()
                        imgs_v = imgs_v.cuda()
                        txts = txts.float().cuda()
                        labels = labels.float().cuda()
                t_view1_feature, t_view2_feature = model_ft(textfea=txts, img=imgs, img_v=imgs_v)
                t_imgs.append(t_view1_feature.cpu().numpy())
                t_txts.append(t_view2_feature.cpu().numpy())
                t_labels.append(labels.cpu().numpy())
        t_imgs = np.concatenate(t_imgs)
        t_txts = np.concatenate(t_txts)
                # t_labels = np.concatenate(t_labels).argmax(1)
        t_labels = np.concatenate(t_labels)
        view1_feature = t_imgs
        view2_feature = t_txts
        label = t_labels
    if args.Avg_MAP_data_save:
        sio.savemat(noise_result_path('Avg_MAP_data/' + dataset + '_Avg_MAP_%.1f_%d_'%(noisy_ratio, warm_up_epoch) +'.mat', noise_mode),{'MAPI2T_list':MAPI2T_list,'MAPT2I_list':MAPT2I_list})
    if args.CSA_save:
        sio.savemat(noise_result_path('CSA/'+ dataset + 'CSA_%.1f.mat'%(noisy_ratio), noise_mode),{'step1_counts_list':step1_counts_list, 'correct_amp_list':correct_amp_list, 'wrong_amp_list':wrong_amp_list})
    # sio.savemat('barycenters/' + dataset + '_barycenters_%.1f_%d.mat'%(noisy_ratio, warm_up_epoch),{'barycenters':W})
    if args.test_features_save:
        sio.savemat(noise_result_path('features/' + dataset + '_' + str(0) + '_' + str(noisy_ratio) + '.mat', noise_mode), {'test_fea':view1_feature,
                                                                    'test_lab':label})
        sio.savemat(noise_result_path('features/' + dataset + '_' + str(1) + '_' + str(noisy_ratio) + '.mat', noise_mode), {'test_fea':view2_feature,
                                                                    'test_lab':label})

    img_to_txt = fx_calc_map_multilabel(view1_feature, view2_feature, label, metric='cosine')
    print('...Image to Text MAP = {}'.format(img_to_txt))

    txt_to_img = fx_calc_map_multilabel(view2_feature, view1_feature, label, metric='cosine')
    print('...Text to Image MAP = {}'.format(txt_to_img))

    print('...Average MAP = {}'.format(((img_to_txt + txt_to_img) / 2.)))
    logger.info('...Image to Text MAP = {}'.format(img_to_txt))
    logger.info('...Text to Image MAP = {}'.format(txt_to_img))
    logger.info('...Average MAP = {}'.format(((img_to_txt + txt_to_img) / 2.)))



    if dataset == '3D_MNIST':
        view1_feature, view2_feature = model_ft(torch.tensor(input_data_par['img_train']).float().cuda(), torch.tensor(input_data_par['pt_train']).float().cuda())
        label = input_data_par['label_train']
        view1_feature = view1_feature.sign().detach().cpu().numpy()
        view2_feature = view2_feature.sign().detach().cpu().numpy()
    else:
        t_imgs, t_txts, t_labels = [], [], []
        with torch.no_grad():
            for imgs, imgs_v, txts, labels, ori_labels, index in data_loader['train']:
                if torch.cuda.is_available():
                        imgs = imgs.cuda()
                        imgs_v = imgs_v.cuda()
                        txts = txts.float().cuda()
                        labels = labels.float().cuda()
                t_view1_feature, t_view2_feature = model_ft(textfea=txts, img=imgs, img_v=imgs_v)
                t_imgs.append(t_view1_feature.sign().cpu().numpy())
                t_txts.append(t_view2_feature.sign().cpu().numpy())
                t_labels.append(labels.cpu().numpy())
        t_imgs = np.concatenate(t_imgs)
        t_txts = np.concatenate(t_txts)
                # t_labels = np.concatenate(t_labels).argmax(1)
        t_labels = np.concatenate(t_labels)
        view1_feature = t_imgs
        view2_feature = t_txts
        label = t_labels
    label = np.argmax(label, axis=1)
    sio.savemat(noise_result_path('features/' + dataset + '_' + str(0) + '_' + str(noisy_ratio) + '_train.mat', noise_mode), {'train_fea':view1_feature,
                                                                'train_lab':label})
    sio.savemat(noise_result_path('features/' + dataset + '_' + str(1) + '_' + str(noisy_ratio) + '_train.mat', noise_mode), {'train_fea':view2_feature,
                                                                'train_lab':label})
