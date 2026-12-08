from __future__ import print_function
from __future__ import division
import torch
import torch.nn.functional as F
import torch.nn as nn
import torchvision
import time
import copy
import os
from evaluate import fx_calc_map_multilabel, test_mnist, test_modelnet
import numpy as np
from losses import cross_modal_contrastive_ctriterion
from collections import defaultdict
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
print("PyTorch Version: ", torch.__version__)
print("Torchvision Version: ", torchvision.__version__)
def calc_loss(predict1, predict2, labels, configs):
    q = configs.q
    tmp1 = (1. - torch.sum(labels.float() * predict1, dim=1) ** q).div(q)
    tmp2 = (1. - torch.sum(labels.float() * predict2, dim=1) ** q).div(q)
    return tmp1, tmp2
def calc_label_sim(label_1, label_2):
    Sim = label_1.float().mm(label_2.float().t()) 
    return Sim
def random_labels(labels, num_class):

    comp = torch.zeros_like(labels)

    for i in range(labels.shape[0]):
        true_idx = torch.argmax(labels[i])
        rand_idx = torch.randint(0, num_class, (1,)).item()

        while rand_idx == true_idx:
            rand_idx = torch.randint(0, num_class, (1,)).item()

        comp[i, rand_idx] = 1

    return comp
def divide_sample(model, epoch, train_loader, W, configs):
    model.eval()
    t_imgs_fea, t_txts_fea, t_labels, t_labels_ori, sample_ids = [], [], [], [], []
    clean_indexs, noisy_indexs, t_logits, t_energy_at_annotation = [], [], [], []
    with torch.no_grad():
        for data in train_loader:
            if configs.dataset == '3D_MNIST':
                imgs, txts, labels_noisy, labels_ori, index = data
            else:
                imgs, imgs_v, txts, labels_noisy, labels_ori, index = data
                if torch.cuda.is_available():
                    imgs_v = imgs_v.float().cuda()
            clean_mask_global = (torch.argmax(labels_noisy, dim=1) == torch.argmax(labels_ori, dim=1))
            noisy_mask_global = ~clean_mask_global
            clean_indexs.append(index[clean_mask_global])
            noisy_indexs.append(index[noisy_mask_global])

            if torch.cuda.is_available():
                imgs = imgs.float().cuda()
                txts = txts.float().cuda()
                labels_noisy = labels_noisy.float().cuda()
                labels_ori = labels_ori.float().cuda()

            t_view1_feature, t_view2_feature = model(imgfea=imgs, textfea=txts) if configs.dataset == '3D_MNIST' else \
            model(img=imgs, img_v=imgs_v, textfea=txts)
            logits_v1 = t_view1_feature.view(t_view1_feature.shape[0], -1).mm(W.T)
            logits_v2 = t_view2_feature.view(t_view2_feature.shape[0], -1).mm(W.T)
            logits_v1 = F.relu(logits_v1)
            logits_v2 = F.relu(logits_v2)
            logits = 1 - (1-logits_v1) * (1-logits_v2)
            logits = logits.clamp(-20, 20)
            energy_at_annotation = -(labels_noisy*logits).sum(1)

            t_logits.append(logits.cpu())
            t_energy_at_annotation.append(energy_at_annotation.cpu())
            t_imgs_fea.append(t_view1_feature.cpu())
            t_txts_fea.append(t_view2_feature.cpu())
            t_labels.append(labels_noisy.cpu())
            t_labels_ori.append(labels_ori.cpu())
            sample_ids.append(index.cpu())
    t_imgs_fea = torch.cat(t_imgs_fea, dim=0)
    t_txts_fea = torch.cat(t_txts_fea, dim=0)
    t_labels = torch.cat(t_labels, dim=0)
    t_labels_ori = torch.cat(t_labels_ori, dim=0)
    sample_ids = torch.cat(sample_ids, dim=0)
    clean_indexs = torch.cat(clean_indexs, dim=0)
    noisy_indexs = torch.cat(noisy_indexs, dim=0)
    t_logits = torch.cat(t_logits, dim=0)
    t_energy_at_annotation = torch.cat(t_energy_at_annotation, dim=0)

    t_labels_tmp = torch.argmax(t_labels, dim=1)
    t_labels_ori_tmp = torch.argmax(t_labels_ori, dim=1)
    for c in range(configs.data_class):
        idx = (t_labels_tmp == c)
        if idx.sum() <= 1:
            continue
        class_energy = t_energy_at_annotation[idx]
        min_c = class_energy.min()
        max_c = class_energy.max()
        # Avoid division by zero
        denom = (max_c - min_c).clamp(min=1e-6)
        # Min-max normalization to [0, 1]
        t_energy_at_annotation[idx] = (class_energy - min_c) / denom

    top2 = torch.topk(t_logits, k=2, dim=1).values
    t_margin = top2[:, 0] - top2[:, 1]
    
    clean_mask_energy = (t_energy_at_annotation <= configs.threshold_energy)
    noisy_mask_energy = ~clean_mask_energy
    clean_ids_step1 = sample_ids[clean_mask_energy]
    noisy_ids_step1 = sample_ids[noisy_mask_energy]

    def compute_selection_accuracy(pred_ids, clean_indexs):
        pred_set = set(pred_ids.cpu().numpy().tolist())
        real_clean_set = set(clean_indexs.cpu().numpy().tolist())
        correct = len(pred_set & real_clean_set)
        accuracy = correct / len(pred_set) if len(pred_set) > 0 else 0.0
        return accuracy, correct
    acc1_clean, correct1_clean = compute_selection_accuracy(clean_ids_step1, clean_indexs)
    acc1_noisy, correct1_noisy = compute_selection_accuracy(noisy_ids_step1, noisy_indexs)
    print(f"\n[Step 1: Initial Energy Purification]")
    print(f"Clean samples: {correct1_clean}/{clean_ids_step1.shape[0]}, Accuracy: {acc1_clean:.4f}")
    print(f"Noisy samples: {correct1_noisy}/{noisy_ids_step1.shape[0]}, Accuracy: {acc1_noisy:.4f}")

     # Count classes after Step 1
    id_to_status = {sid.item(): (t_labels_tmp[i].item() == t_labels_ori_tmp[i].item()) 
                    for i, sid in enumerate(sample_ids)}
    id_to_label = {sid.item(): t_labels_tmp[i].item() for i, sid in enumerate(sample_ids)}
    step1_counts = [0] * configs.data_class
    correct_amp = [0] * configs.data_class
    wrong_amp = [0] * configs.data_class
    # Recount classes after Step 1
    step1_counts_dict = defaultdict(int)
    for sid in clean_ids_step1.cpu().numpy():
        lbl = id_to_label[sid]
        step1_counts_dict[lbl] += 1
        step1_counts[lbl] = step1_counts_dict[lbl] # Store counts
    print(f"Step 1 Class Distribution: {dict(step1_counts_dict)}")

    if epoch % 5 == 0 and configs.energy_plot:
        img_path = f'Img/{epoch}_{configs.dataset}_{configs.noisy_ratio}_clean_vs_noisy_energy.pdf'
        plot_uncertainty_distribution(configs.dataset, t_energy_at_annotation, sample_ids, clean_indexs, noisy_indexs, epoch, img_path)

    final_clean_ids, final_noisy_ids = clean_ids_step1, noisy_ids_step1
    
    if configs.clean_sample_amplification:
        # Move inputs to the available device
        device = t_energy_at_annotation.device
        final_clean_ids, final_noisy_ids = Clean_sample_amplification(
            clean_ids_step1.to(device),
            noisy_ids_step1.to(device),
            t_energy_at_annotation.to(device),
            t_labels.to(device),
            sample_ids.to(device),
            data_class=configs.data_class,
            a=configs.a,
            min_samples=10,
            max_amplify_ratio=0.5
        )
        
        # Move to CPU for statistics
        final_clean_ids = final_clean_ids.cpu()
        final_noisy_ids = final_noisy_ids.cpu()

        acc2_clean, correct2_clean = compute_selection_accuracy(final_clean_ids, clean_indexs)
        acc2_noisy, correct2_noisy = compute_selection_accuracy(final_noisy_ids, noisy_indexs)
        
        print(f"\n[Step 2: After Amplification]")
        print(f"Clean samples: {correct2_clean}/{final_clean_ids.shape[0]}, Accuracy: {acc2_clean:.4f}")
        print(f"Noisy samples: {correct2_noisy}/{final_noisy_ids.shape[0]}, Accuracy: {acc2_noisy:.4f}")

        # Track amplification counts and correctness
        step1_set = set(clean_ids_step1.cpu().numpy())
        step2_set = set(final_clean_ids.cpu().numpy())
        
        # Added sample IDs
        amplified_ids = list(step2_set - step1_set)
        amplified_ids_tensor = torch.tensor(amplified_ids) if amplified_ids else torch.tensor([], dtype=torch.long)
        
        print(f"\n[Amplification Statistics]")
        print(f"Total Amplified Samples: {len(amplified_ids)}")
        
        amp_stats = defaultdict(lambda: {'total_added': 0, 'correct_added': 0, 'wrong_added': 0})
        
        for sid in amplified_ids:
            lbl = id_to_label[sid]
            is_true_clean = id_to_status[sid] # True if label_noisy == label_ori
            
            amp_stats[lbl]['total_added'] += 1
            if is_true_clean:
                amp_stats[lbl]['correct_added'] += 1
            else:
                amp_stats[lbl]['wrong_added'] += 1
        # Store counts by class index
        for c in range(configs.data_class):
            correct_amp[c] = amp_stats[c]['correct_added']
            wrong_amp[c] = amp_stats[c]['wrong_added']
        
        print(f"{'Class':<6} | {'Added':<6} | {'Correct (True Clean)':<18} | {'Wrong (Noise Leak)':<16}")
        print("-" * 55)
        for c in range(configs.data_class):
            s = amp_stats[c]
            if s['total_added'] > 0:
                print(f"{c:<6} | {s['total_added']:<6} | {s['correct_added']:<18} | {s['wrong_added']:<16}")
        
        # Summarize counts
        total_added = sum(v['total_added'] for v in amp_stats.values())
        total_correct = sum(v['correct_added'] for v in amp_stats.values())
        total_wrong = sum(v['wrong_added'] for v in amp_stats.values())
        if total_added > 0:
            print("-" * 55)
            print(f"{'TOTAL':<6} | {total_added:<6} | {total_correct:<18} | {total_wrong:<16} (Precision: {total_correct/total_added:.4f})")

    return final_clean_ids.cpu(), final_noisy_ids.cpu(), step1_counts, correct_amp, wrong_amp

def Clean_sample_amplification(clean_ids,
                               noisy_ids,
                               t_energy_at_annotation,
                               t_labels,
                               sample_ids,
                               data_class,
                               a=0.4,
                               min_samples=5,
                               max_amplify_ratio=0.5):
    
    device = t_energy_at_annotation.device

    if not isinstance(clean_ids, torch.Tensor): clean_ids = torch.tensor(clean_ids, device=device)
    if not isinstance(noisy_ids, torch.Tensor): noisy_ids = torch.tensor(noisy_ids, device=device)
    
    # Build boolean masks
    # isin is suitable for this dataset size
    clean_mask = torch.isin(sample_ids, clean_ids)
    noisy_mask = torch.isin(sample_ids, noisy_ids)

    labels_idx = torch.argmax(t_labels, dim=1)

    total_class_counts = torch.zeros(data_class, device=device, dtype=torch.int)
    current_clean_counts = torch.zeros(data_class, device=device, dtype=torch.int)

    for c in range(data_class):
        class_total_mask = (labels_idx == c)
        total_class_counts[c] = class_total_mask.sum()
        current_clean_counts[c] = (class_total_mask & clean_mask).sum()

    new_clean_mask = clean_mask.clone()
    amplification_log = []

    print(f"--- Starting Amplification (Target Ratio: {a}) ---")

    for c in range(data_class):
        N_total = total_class_counts[c].item()
        N_clean_current = current_clean_counts[c].item()

        if N_total == 0:
            continue

        target_count = int(N_total * a)
        target_count = max(target_count, min_samples)
    
        needed = target_count - N_clean_current
        if needed <= 0:
            continue

        # Find candidates of this class in the noisy pool
        candidate_mask = (labels_idx == c) & noisy_mask
        candidate_indices = torch.where(candidate_mask)[0]

        if len(candidate_indices) == 0:
            print(f"Class {c}: Need {needed}, but no candidates in noisy pool.")
            continue

        candidate_energy = t_energy_at_annotation[candidate_indices]

        sorted_idx = torch.argsort(candidate_energy)
        
        max_allowed_pick = int(len(candidate_indices) * max_amplify_ratio)
        select_num = min(needed, max_allowed_pick)

        if select_num > 0:
            selected_indices = candidate_indices[sorted_idx[:select_num]]
            new_clean_mask[selected_indices] = True
            
            log_msg = f"Class {c}: Total={N_total}, Target={target_count}, Current={N_clean_current} -> Added {select_num}"
            print(log_msg)
            amplification_log.append(log_msg)
        else:
            print(f"Class {c}: Need {needed}, but limited by max_amplify_ratio (0 picked).")

    final_clean_ids = sample_ids[new_clean_mask]
    final_noisy_ids = sample_ids[~new_clean_mask]

    return final_clean_ids, final_noisy_ids


def warm_up_epoch(model, W, optimizer, train_loader, configs):
    model.train()
    running_loss = 0.0
    running_corrects_img = 0
    running_corrects_txt = 0
    for data in train_loader:
        if configs.dataset == '3D_MNIST':
            imgs, txts, labels, ori_labels, index = data
        else:
            imgs, imgs_v, txts, labels, ori_labels, index = data
            if torch.cuda.is_available():
                imgs_v = imgs_v.cuda()
        if torch.cuda.is_available():
            imgs = imgs.float().cuda()
            txts = txts.float().cuda()
            labels = labels.float().cuda()
            ori_labels = ori_labels.float().cuda()
            index = index.cuda()
            
        if torch.sum(imgs != imgs)>1 or torch.sum(txts != txts)>1:
            print("Data contains Nan.")

                    # zero the parameter gradients
        optimizer.zero_grad()
        # W = emb(torch.eye(configs.data_class).cuda())
        view1_feature, view2_feature = model(imgfea=imgs, textfea=txts) if configs.dataset == '3D_MNIST' else model(img=imgs, img_v=imgs_v, textfea=txts)
        logits_v1 = view1_feature.view(view1_feature.shape[0], -1).mm(W.T)
        logits_v2 = view2_feature.view(view2_feature.shape[0], -1).mm(W.T)
        logits_v1 = F.relu(logits_v1)
        logits_v2 = F.relu(logits_v2)
        logits = 1 - (1-logits_v1) * (1-logits_v2)
        logits = logits.clamp(-20, 20)
        energy = -torch.logsumexp(logits, dim=1)
        pos_mask = labels.bool()
        neg_mask = (~pos_mask)

        # Mask excluded classes with -inf for logsumexp
        logits_pos = logits.masked_fill(~pos_mask, float('-inf'))
        logits_neg = logits.masked_fill(~neg_mask, float('-inf'))

        # Apply logsumexp over all positive classes
        pos_energy = -torch.logsumexp(logits_pos, dim=1)
        neg_energy = -torch.logsumexp(logits_neg, dim=1)

        # margin ranking loss
        delta = torch.sigmoid(neg_energy - pos_energy)
        delta = delta.clamp(min=1e-6, max=1-1e-6)
        # delta = pos_energy - energy

        loss_energy = -torch.mean(delta.log())

        loss_crc = cross_modal_contrastive_ctriterion([view1_feature, view2_feature])
        loss = configs.lamda * loss_energy + configs.alpha * loss_crc
        # backward + optimize only if in training phase
        loss.backward()
        optimizer.step()
        # clean_index = torch.argmax(labels, dim=1) == torch.argmax(ori_labels, dim=1)
        # logits_v1 = logits_v1[clean_index]
        # logits_v2 = logits_v2[clean_index]
        # ori_labels = ori_labels[clean_index]
        running_corrects = torch.sum(torch.argmax(logits, dim=1) == torch.argmax(ori_labels, dim=1))
        running_loss += loss.item()
    epoch_loss = running_loss / len(train_loader.dataset)
    epoch_acc = running_corrects / len(train_loader.dataset)
    print(f"Acc: {epoch_acc:.4f}")
    return epoch_loss


def train_clean(model, epoch, W, optimizer, clean_loader, configs):
    model.train()
    running_loss = 0.0
    running_corrects_img = 0
    running_corrects_txt = 0
    for data in clean_loader:
        if configs.dataset == '3D_MNIST':
            imgs, txts, labels, ori_labels, index = data
        else:
            imgs, imgs_v, txts, labels, ori_labels, index = data
            if torch.cuda.is_available():
                imgs_v = imgs_v.cuda()
        if torch.cuda.is_available():
            imgs = imgs.float().cuda()
            txts = txts.float().cuda()
            labels = labels.float().cuda()
            ori_labels = ori_labels.float().cuda()
            index = index.cuda()
            
        if torch.sum(imgs != imgs)>1 or torch.sum(txts != txts)>1:
            print("Data contains Nan.")

                    # zero the parameter gradients
        optimizer.zero_grad()
        # W = emb(torch.eye(configs.data_class).cuda())
        view1_feature, view2_feature = model(imgfea=imgs, textfea=txts) if configs.dataset == '3D_MNIST' else model(img=imgs, img_v=imgs_v, textfea=txts)
        logits_v1 = view1_feature.view(view1_feature.shape[0], -1).mm(W.T)
        logits_v2 = view2_feature.view(view2_feature.shape[0], -1).mm(W.T)
        logits_v1 = F.relu(logits_v1)
        logits_v2 = F.relu(logits_v2)
        logits = 1 - (1-logits_v1) * (1-logits_v2)
        logits = logits.clamp(-20, 20)
        energy = -torch.logsumexp(logits, dim=1)
        pos_mask = labels.bool()
        neg_mask = (~pos_mask)

        # Mask excluded classes with -inf for logsumexp
        logits_pos = logits.masked_fill(~pos_mask, float('-inf'))
        logits_neg = logits.masked_fill(~neg_mask, float('-inf'))

        # Apply logsumexp over all positive classes
        pos_energy = -torch.logsumexp(logits_pos, dim=1)
        neg_energy = -torch.logsumexp(logits_neg, dim=1)

        # margin ranking loss
        delta = torch.sigmoid(neg_energy - pos_energy)
        delta = delta.clamp(min=1e-6, max=1-1e-6)
        q = min(1.0, 0.005 * epoch)

        # loss_energy = torch.mean((1 - delta.pow(q)) / q)
        loss_energy = -torch.mean(delta.log())

        loss_crc = cross_modal_contrastive_ctriterion([view1_feature, view2_feature])
        loss = configs.lamda * loss_energy + configs.alpha * loss_crc
                
        # backward + optimize only if in training phase
        loss.backward()
        optimizer.step()
        # clean_index = torch.argmax(labels, dim=1) == torch.argmax(ori_labels, dim=1)
        # logits_v1 = logits_v1[clean_index]
        # logits_v2 = logits_v2[clean_index]
        # ori_labels = ori_labels[clean_index]
        running_corrects = torch.sum(torch.argmax(logits, dim=1) == torch.argmax(ori_labels, dim=1))
        running_loss += loss.item()
    epoch_loss = running_loss / len(clean_loader.dataset)
    epoch_acc = running_corrects / len(clean_loader.dataset)
    print(f"Acc: {epoch_acc:.4f}")
    return epoch_loss, W
def train_noisy(model, W, optimizer, clean_loader, configs):
    model.train()
    running_loss = 0.0
    running_corrects_img = 0
    running_corrects_txt = 0
    for data in clean_loader:
        if configs.dataset == '3D_MNIST':
            imgs, txts, labels, ori_labels, index = data
        else:
            imgs, imgs_v, txts, labels, ori_labels, index = data
            if torch.cuda.is_available():
                imgs_v = imgs_v.cuda()
        if torch.cuda.is_available():
            imgs = imgs.float().cuda()
            txts = txts.float().cuda()
            labels = labels.float().cuda()
            ori_labels = ori_labels.float().cuda()
            index = index.cuda()
            
        if torch.sum(imgs != imgs)>1 or torch.sum(txts != txts)>1:
            print("Data contains Nan.")

                    # zero the parameter gradients
        optimizer.zero_grad()
        # W = emb(torch.eye(configs.data_class).cuda())
        view1_feature, view2_feature = model(imgfea=imgs, textfea=txts) if configs.dataset == '3D_MNIST' else model(img=imgs, img_v=imgs_v, textfea=txts)
        logits_v1 = view1_feature.view(view1_feature.shape[0], -1).mm(W.T)
        logits_v2 = view2_feature.view(view2_feature.shape[0], -1).mm(W.T)
        logits_v1 = F.relu(logits_v1)
        logits_v2 = F.relu(logits_v2)
        logits = 1 - (1-logits_v1) * (1-logits_v2)
        logits = logits.clamp(-20, 20)
        # pseudo_labels = torch.argmax(logits, dim=1)
        # pseudo_labels_onehot = F.one_hot(pseudo_labels, num_classes=configs.data_class).float()
        complementary_labels = random_labels(ori_labels, ori_labels.shape[1])

        pos_mask = complementary_labels.bool()
        # pos_mask = pseudo_labels_onehot.bool()
        neg_mask = (~pos_mask)

        # Mask excluded classes with -inf for logsumexp
        logits_pos = logits.masked_fill(~pos_mask, float('-inf'))
        logits_neg = logits.masked_fill(~neg_mask, float('-inf'))

        # Apply logsumexp over all positive classes
        pos_energy = -torch.logsumexp(logits_pos, dim=1)
        neg_energy = -torch.logsumexp(logits_neg, dim=1)

        # margin ranking loss
        delta = torch.sigmoid(neg_energy - pos_energy)
        delta = delta.clamp(min=1e-6, max=1-1e-6)
        # delta = pos_energy - energy

        # loss_complementary = torch.mean((1-delta)**2)
        loss_complementary = torch.mean(delta)

        loss_crc = cross_modal_contrastive_ctriterion([view1_feature, view2_feature])
        loss = configs.alpha * loss_crc + configs.beta * loss_complementary
                
        # backward + optimize only if in training phase
        loss.backward()
        optimizer.step()
        running_corrects = torch.sum(torch.argmax(logits, dim=1) == torch.argmax(ori_labels, dim=1))
        running_loss += loss.item()
    epoch_loss = running_loss / len(clean_loader.dataset)
    epoch_acc = (running_corrects) / (len(clean_loader.dataset))
    print(f"Correction Acc: {epoch_acc:.4f}")
    return epoch_loss, W






def plot_uncertainty_distribution(dataset,
                                  data,        # torch.Tensor (N,)
                                  sample_ids,         # torch.Tensor (N,)
                                  real_clean_ids,     # torch.Tensor
                                  real_noisy_ids,     # torch.Tensor
                                  epoch,
                                  img_path):

    """
    uncertainty: (N,) tensor, per-sample uncertainty (e.g., energy)
    sample_ids: (N,) tensor, sample IDs
    real_clean_ids: ground-truth clean sample IDs
    real_noisy_ids: ground-truth noisy sample IDs
    """

    if not os.path.exists('Img'):
        os.makedirs('Img')

    # Convert to NumPy
    data = data.cpu().numpy()
    sample_ids = sample_ids.cpu().numpy()
    clean_set = set(real_clean_ids.cpu().numpy().tolist())
    noisy_set = set(real_noisy_ids.cpu().numpy().tolist())

    # Build masks
    real_clean_mask = np.array([sid in clean_set for sid in sample_ids])
    real_noisy_mask = np.array([sid in noisy_set for sid in sample_ids])

    clean_vals = data[real_clean_mask]
    noisy_vals = data[real_noisy_mask]

    # ========= Histogram =========
    plt.figure(figsize=(9, 7))
    plt.clf()

    plt.hist(clean_vals,
             bins=50,
             density=True,
             alpha=0.4,
             color='green',
             label='Clean')

    plt.hist(noisy_vals,
             bins=50,
             density=True,
             alpha=0.4,
             color='red',
             label='Noisy')

    plt.xlabel('Energy under annotated class', fontsize=26)
    plt.ylabel('Density', fontsize=26)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, 0.98),fontsize=24)
    plt.tight_layout()

    plt.savefig(img_path)
    plt.close()

def plot_category_distribution(class_counts, epoch, dataset_name, save_path):
    """
    Plot per-class counts in the clean subset.
    
    Parameters:
    - class_counts: dict, {class_id: count}
    - epoch: int, current epoch
    - dataset_name: str, dataset name
    - save_path: str, output path
    """
    # Set plot style
    plt.style.use('seaborn-v0_8-whitegrid') # Use 'seaborn-whitegrid' or the default on older versions
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Prepare data
    classes = sorted(class_counts.keys())
    counts = [class_counts[c] for c in classes]
    total = sum(counts)
    
    # Set x-axis positions
    x_pos = np.arange(len(classes))
    
    # Choose bar colors
    # Map counts to viridis colors
    colors = plt.cm.viridis(np.linspace(0.4, 0.9, len(classes)))
    
    # Draw bars
    bars = ax.bar(x_pos, counts, color=colors, edgecolor='black', linewidth=1.2, alpha=0.8)
    
    # Set title and labels
    title = f"Clean Subset Category Distribution\n(Epoch {epoch}, Dataset: {dataset_name})"
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Category Index', fontsize=12)
    ax.set_ylabel('Number of Samples', fontsize=12)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(c) for c in classes], fontsize=10)
    
    # Label bars with counts
    for i, (bar, count) in enumerate(zip(bars, counts)):
        height = bar.get_height()
        percentage = (count / total * 100) if total > 0 else 0
        
        # Label: count (percentage)
        label_text = f'{count}\n({percentage:.1f}%)'
        
        ax.text(
            bar.get_x() + bar.get_width() / 2., 
            height, 
            label_text, 
            ha='center', va='bottom', 
            fontsize=9, 
            fontweight='bold',
            color='darkblue'
        )
        
    # Adjust layout to avoid clipping
    plt.tight_layout()
    
    # Save figure
    # Create the output directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Distribution plot saved to: {save_path}")
    
    # Uncomment to display the figure locally
    # plt.show()
    
    plt.close(fig)

    


        


        