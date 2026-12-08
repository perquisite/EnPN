from torch.utils.data.dataset import Dataset
from scipy.io import loadmat, savemat
import scipy.io as sio
from torch.utils.data import DataLoader
import numpy as np
import h5py
import os
import glob
import json
from torchvision import transforms, datasets
import random
import hashlib
from PIL import Image
import torch
# class DataLoaderX(DataLoader):

#     def __iter__(self):
#         return BackgroundGenerator(super().__iter__())


class MINISTDataSet(Dataset):
    def __init__(
            self,
            images,
            pts,
            labels,
            ori_labels,
            partition='train'):
        self.images = images
        self.pts = pts
        self.labels = labels
        self.ori_labels = ori_labels
        self.partition = partition

    def __getitem__(self, index):
        img = self.images[index]
        pt = self.pts[index]
        label = self.labels[index]
        ori_label = self.ori_labels[index]
        return img, pt, label, ori_label, index

    def __len__(self):
        count = len(self.images)
        return count
    
class ModelNetDataSet(Dataset):
    def __init__(
            self,
            img_lst,
            pts,
            labels,
            ori_labels,
            partition='train'):
        self.img_lst = img_lst
        self.pts = pts
        self.labels = labels
        self.ori_labels = ori_labels
        self.dataset_dir = '/home/puruitao/datasets/'
        self.partition = partition
        self.img_train_transform = transforms.Compose([
            transforms.RandomCrop(224),
            transforms.Resize(112),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        self.img_test_transform = transforms.Compose([
            transforms.CenterCrop(224),
            transforms.Resize(112),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        self.seed_list = range(180)
        self.total_seeds = len(self.seed_list)
        self.i = 0
    def __getitem__(self, index):
        img, img_v = self.get_img(index)
        ori_label = self.ori_labels[index]
        # mesh_feat,target,ori_label,tag = self.get_mesh(item)
        pt = self.pts[index]
        label = self.labels[index]

        ori_label = self.ori_labels[index]

        return img, img_v, pt, label, ori_label, index
    

    def __len__(self):
        count = self.labels.shape[0]
        return count
    def get_img(self, index):
        # Get Image Data first
        seed = self.seed_list[self.i]
        self.i = (self.i + 1) % self.total_seeds
        random.seed(seed)
        names = self.img_lst[index]
        names = names.split('/')
        
        #randomly select one image from the 12 images for each object
        img_idx = random.randint(0, 179)
        # img_idx = 1
        img_names =self.dataset_dir+'ModelNet40-Images-180/%s/%s/%s.%d.png' % (names[0], names[1][:-4], names[1][:-4], img_idx)
        img = Image.open(img_names).convert('RGB')

        img_idx2 = random.randint(0, 179)
        # img_idx2 = 90
        while img_idx == img_idx2:
            img_idx2 = random.randint(0, 179)

        img_name2 =self.dataset_dir+'ModelNet40-Images-180/%s/%s/%s.%d.png' % (names[0], names[1][:-4], names[1][:-4], img_idx2)
        img2 = Image.open(img_name2).convert('RGB')



        if self.partition == 'train':
            img = self.img_train_transform(img)
            img2 = self.img_train_transform(img2)
        else:
            img = self.img_test_transform(img)
            img2 = self.img_test_transform(img2)

        return img, img2


    # def get_mesh(self, index):
    #     mesh_feat = self.mesh_feat[index]
    #     label = self.label[index]
    #     ori_label = self.ori_label[index]
    #     tag = self.tag[index]
        
    #     return mesh_feat,label,ori_label,tag
def to_one_hot(x, classes):
        if len(x.shape) == 1 or x.shape[1] == 1:
            one_hot = (classes.reshape([1, -1]) == x.reshape([-1, 1])).astype('float32')
            labels = one_hot
            y = labels
        return y
def row_normalize(matrix):
    norms = np.linalg.norm(matrix, ord=2, axis=1, keepdims=True)
    normalized_matrix = matrix / norms
    return normalized_matrix
def ind2vec(ind, N=None):
    ind = np.asarray(ind)
    if N is None:
        N = ind.max() + 1
    return np.arange(N) == np.repeat(ind, N, axis=1)

def load_data(partition,dataset_dir):
    all_data = []
    all_label = []
    img_lst = []
    if partition=="train":
        orders=[3,4,0,1,2]
    else:
        orders=[0,1]
    h5_list = [os.path.join(dataset_dir, 'modelnet40_ply_hdf5_2048', 'ply_data_%s%s.h5'%(partition, index)) for index in orders]
    for h5_name in h5_list:
        split = h5_name[-4]
        jason_name = dataset_dir+'modelnet40_ply_hdf5_2048/ply_data_' + partition +'_' + split + '_id2file.json'

        with open(jason_name) as json_file:
            images = json.load(json_file)
        img_lst = img_lst + images
        f = h5py.File(h5_name,mode='r')
        data = f['data'][:].astype('float32')
        label = f['label'][:].astype('int64')
        f.close()
        all_data.append(data)
        all_label.append(label)
    all_data = np.concatenate(all_data, axis=0)
    all_label = np.concatenate(all_label, axis=0) # DEBUG:
    print(len(all_data), len(all_label), len(img_lst))
    return all_data, all_label, img_lst

def load_modelnet10_data(partition, dataset_dir):
    all_data = []
    all_label = []
    img_lst = []
    for h5_name in sorted(glob.glob(os.path.join(dataset_dir, 'modelnet10_hdf5_2048', '%s*.h5'%partition)), reverse=True):
        split = h5_name[-4]
        jason_name = dataset_dir+'modelnet10_hdf5_2048/'+partition + split + '_id2file.json'
        with open(jason_name) as json_file:
            images = json.load(json_file)

        img_lst = img_lst + images
        f = h5py.File(h5_name)
        data = f['data'][:].astype('float32')
        label = f['label'][:].astype('int64')
        f.close()
        all_data.append(data)
        all_label.append(label)
    all_data = np.concatenate(all_data, axis=0)
    all_label = np.concatenate(all_label, axis=0) # DEBUG:
    return all_data, all_label, img_lst
def _validate_noise_inputs(labels, noisy_radio, noise_mode):
    if noise_mode not in ['sym', 'asym', 'idn']:
        raise ValueError('Unsupported noise_mode: %s' % noise_mode)
    if not np.isfinite(noisy_radio) or not 0 <= noisy_radio <= 1:
        raise ValueError('noise ratio must be between 0 and 1')
    labels = np.asarray(labels)
    if labels.ndim != 2 or labels.shape[1] == 0:
        raise ValueError('labels must be a nonempty-width N x C binary matrix')
    if not np.isin(labels, [0, 1]).all() or np.any(labels.sum(axis=1) == 0):
        raise ValueError('each training label must contain at least one active class')
    if noise_mode in ['asym', 'idn'] and np.any(labels.sum(axis=1) != 1):
        raise ValueError('%s noise requires single-label one-hot input' % noise_mode)
    return labels


def get_noisylabels(labels, noisy_radio, noise_mode, seed=1):
    """Generate labels with local RNGs; the ratio selects samples, not guaranteed flips."""
    labels = _validate_noise_inputs(labels, noisy_radio, noise_mode)
    np_rng = np.random.RandomState(seed)
    py_rng = random.Random(seed)
    labels_num = np.sum(labels, axis=1)
    class_num = labels.shape[1]
    inx = np.arange(class_num)
    np_rng.shuffle(inx)
    transition = {i: i for i in range(class_num)}
    half_num = int(class_num // 2)
    for i in range(half_num):
        transition[inx[i]] = int(inx[half_num + i])

    data_num = labels.shape[0]
    idx = list(range(data_num))
    py_rng.shuffle(idx)
    num_noise = int(noisy_radio * data_num)
    noise_idx = set(idx[:num_noise])
    if noise_mode == 'idn' and num_noise > 0:
        if class_num < 2:
            raise ValueError('idn noise requires at least two classes')
        # Per-instance random transition weights, as in the supplied reference.
        # These weights are not conditioned on image/point-cloud features.
        instance_transition = np_rng.random_sample((data_num, class_num))
        instance_transition[np.arange(data_num), np.argmax(labels, axis=1)] = 0.0
        instance_transition /= instance_transition.sum(axis=1, keepdims=True)

    noise_label = np.zeros((data_num, class_num), dtype=int)
    for i in range(data_num):
        if i in noise_idx:
            if noise_mode == 'sym':
                tmp = int(labels_num[i])
                index = np_rng.choice(class_num, tmp, replace=False)
                noise_label[i, index] = 1
            elif noise_mode == 'asym':
                label_idx = np.argmax(labels[i])
                noiselabel = transition[label_idx]
                noise_label[i, noiselabel] = 1
            elif noise_mode == 'idn':
                noiselabel = np_rng.choice(class_num, p=instance_transition[i])
                noise_label[i, noiselabel] = 1
        else:
            noise_label[i, :] = labels[i, :]
    return noise_label


def load_or_create_noisy_labels(labels, data_name, noise_ratio, noise_mode,
                                seed=1, root_dir='/home/puruitao/datasets/noisy_labels_2d_3d'):
    """Share the same validated cache across methods without replacing old experiments."""
    labels = _validate_noise_inputs(labels, noise_ratio, noise_mode)
    noise_file = os.path.join(root_dir, data_name + '_noise_labels_%g_' % noise_ratio) + noise_mode + '.mat'
    clean_hash = hashlib.sha256(np.ascontiguousarray(labels, dtype=np.uint8).tobytes()).hexdigest()
    exists = os.path.exists(noise_file)
    if exists:
        saved = sio.loadmat(noise_file)
        if 'noisy_label' not in saved:
            raise ValueError('Noise cache has no noisy_label field: %s' % noise_file)
        noise_label = saved['noisy_label']
        if 'noise_seed' in saved and int(saved['noise_seed'].item()) != seed:
            raise ValueError('Noise seed differs from cached seed in %s; use the cached seed or a separate cache.' % noise_file)
        if 'clean_labels_sha256' in saved and str(saved['clean_labels_sha256'].item()) != clean_hash:
            raise ValueError('Training label order/content differs from noise cache: %s' % noise_file)
    else:
        noise_label = get_noisylabels(labels, noise_ratio, noise_mode, seed)

    if (noise_label.shape != labels.shape or not np.isin(noise_label, [0, 1]).all()
            or not np.array_equal(noise_label.sum(axis=1), labels.sum(axis=1))):
        raise ValueError('Invalid noisy labels (shape, binary values, or active-class counts) in %s; '
                         'check and rebuild the cache before training.' % noise_file)

    changed = np.any(noise_label != labels, axis=1)
    actual_ratio = float(changed.mean()) if len(changed) else 0.0
    if not exists:
        os.makedirs(root_dir, exist_ok=True)
        sio.savemat(noise_file, {
            'noisy_label': noise_label,
            'noise_seed': seed,
            'noise_mode': noise_mode,
            'noise_ratio': noise_ratio,
            'selected_noise_count': int(noise_ratio * len(labels)),
            'actual_noise_ratio': actual_ratio,
            'clean_labels_sha256': clean_hash,
        })
    print('Noise labels %s: %s; mode=%s, selected_ratio=%g, actual_flip_ratio=%.6f (%d/%d)' % (
        'loaded' if exists else 'saved', noise_file, noise_mode, noise_ratio,
        actual_ratio, int(changed.sum()), len(labels)))
    return noise_label


def noise_result_path(path, noise_mode):
    """Preserve legacy symmetric result names; isolate asymmetric/IDN outputs."""
    if noise_mode == 'sym':
        return path
    stem, extension = os.path.splitext(path)
    return stem + '_' + noise_mode + extension

def get_loader(data_name, batch_size, noise_ratio, noise_mode, noise_seed=1):
    np.random.seed(1)
    classes_emb = None
    if data_name == '3D_MNIST':
        valid_len = 231
        dir = '/home/puruitao/datasets/3D_MNIST'
        img_train = np.load(dir+'/train_img_feat.npy')
        pt_train = np.load(dir+'/train_pt_feat.npy')  
        label_train  = np.load(dir+'/train_ori_label.npy')

        img_test = np.load(dir+'/test_img_feat.npy')
        pt_test = np.load(dir+'/test_pt_feat.npy')  
        label_test = np.load(dir+'/test_ori_label.npy')
    elif data_name == 'ModelNet10':
        dataset_dir = '/home/puruitao/datasets/'
        data_train, label_train, img_lst_train = load_modelnet10_data('train', dataset_dir)
        pt_train = np.load('/home/puruitao/datasets/ModelNet10/train_pt_feat_small.npy')
        # label_noisy = np.load('/home/puruitao/datasets/ModelNet10/train_label_20.npy')
        label_train = np.load('/home/puruitao/datasets/ModelNet10/train_ori_label.npy')

        data_test, label_test, img_lst_test = load_modelnet10_data('test', dataset_dir)
        pt_test = np.load('/home/puruitao/datasets/ModelNet10/test_pt_feat_small.npy')
        label_test = np.load('/home/puruitao/datasets/ModelNet10/test_ori_label.npy')

    elif data_name == 'ModelNet40':
        dataset_dir = '/home/puruitao/datasets/'
        data_train, label_train, img_lst_train = load_data('train', dataset_dir)
        pt_train = np.load('/home/puruitao/datasets/ModelNet40/train_pt_feat_small.npy')
        label_train = np.load('/home/puruitao/datasets/ModelNet40/train_ori_label.npy')

        data_test, label_test, img_lst_test = load_data('test', dataset_dir)
        pt_test= np.load('/home/puruitao/datasets/ModelNet40/test_pt_feat_small.npy')
        label_test = np.load('/home/puruitao/datasets/ModelNet40/test_ori_label.npy')
   
    if len(label_train.shape) == 1 or label_train.shape[1] == 1:
        label_train = ind2vec(label_train.reshape([-1,1])).astype('int16') 
        label_test = ind2vec(label_test.reshape([-1,1])).astype('int16') 
    print(f'train num: {label_train.shape[0]} test num: {label_test.shape[0]}')
    root_dir = '/home/puruitao/datasets/noisy_labels_2d_3d'
    label_noisy = load_or_create_noisy_labels(
        label_train, data_name, noise_ratio, noise_mode, seed=noise_seed, root_dir=root_dir)
    classes = label_train.shape[1]
    imgs = {'train': img_train, 'test': img_test} if data_name == '3D_MNIST' else {'train': img_lst_train, 'test': img_lst_test}
    pts = {'train':pt_train, 'test': pt_test}
    labels = {'train': label_noisy, 'test': label_test}
    ori_labels = {'train': label_train, 'test': label_test}
    if data_name == '3D_MNIST':
        dataset = {x: MINISTDataSet(images=imgs[x], pts=pts[x], labels=labels[x], ori_labels=ori_labels[x], partition=x)
               for x in ['train', 'test']}
    else:
        dataset = {x: ModelNetDataSet(img_lst=imgs[x], pts=pts[x], labels=labels[x], ori_labels=ori_labels[x], partition=x)
               for x in ['train', 'test']}

    shuffle = {'train': True, 'test': False}

    dataloader = {x: DataLoader(dataset[x], batch_size=batch_size,
                                 shuffle=shuffle[x], num_workers=4,prefetch_factor=2) for x in ['train', 'test']}
    
    img_dim = img_train.shape[1] if data_name == '3D_MNIST' else 0
    pt_dim = pt_train.shape[1]
    num_class = label_train.shape[1]

    input_data_par = {}
    input_data_par['img_test'] = img_test if data_name == '3D_MNIST' else img_lst_test
    input_data_par['pt_test'] = pt_test
    input_data_par['label_test'] = label_test
    input_data_par['img_train'] = img_train if data_name == '3D_MNIST' else img_lst_train
    input_data_par['pt_train'] = pt_train
    input_data_par['label_train'] = label_train
    input_data_par['label_noisy'] = label_noisy
    input_data_par['img_dim'] = img_dim
    input_data_par['pt_dim'] = pt_dim
    input_data_par['num_class'] = num_class
    input_data_par['classes'] = classes
    input_data_par['classes_emb'] = classes_emb
    return dataloader, input_data_par
