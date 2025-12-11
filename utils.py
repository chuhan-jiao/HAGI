import numpy as np
import torch
from torch.optim import Adam, AdamW
from tqdm import tqdm
import pickle
import torch.nn.functional as F
import einops
import h5py
from random import randint
import time



def acos_safe(x, eps=1e-6):
    slope = np.arccos(1-eps) / eps
    buf = torch.empty_like(x)
    good = abs(x) <= 1-eps
    bad = ~good
    sign = torch.sign(x[bad])
    buf[good] = torch.acos(x[good])
    buf[bad] = torch.acos(sign * (1 - eps)) - slope*sign*(abs(x[bad]) - 1 + eps)
    return buf

def train(
    model,
    config,
    train_loader,
    valid_loader=None,
    valid_epoch_interval=20,
    foldername="",
):
    #optimizer = Adam(model.parameters(), lr=config["lr"], weight_decay=1e-6)
    optimizer = AdamW(model.parameters(), lr=config["lr"], weight_decay=1e-6)
    if foldername != "":
        output_path = foldername + "/model.pth"

    p1 = int(0.75 * config["epochs"])
    p2 = int(0.9 * config["epochs"])
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[p1, p2], gamma=0.1
    )

    best_valid_loss = 1e10
    for epoch_no in range(config["epochs"]):
        avg_loss = 0
        model.train()
        with tqdm(train_loader, mininterval=5.0, maxinterval=50.0) as it:
            for batch_no, train_batch in enumerate(it, start=1):
                optimizer.zero_grad()

                loss = model(train_batch)
                loss.backward()
                avg_loss += loss.item()
                optimizer.step()
                it.set_postfix(
                    ordered_dict={
                        "avg_epoch_loss": avg_loss / batch_no,
                        "epoch": epoch_no,
                    },
                    refresh=False,
                )
                if batch_no >= config["itr_per_epoch"]:
                    break

            lr_scheduler.step()
        if valid_loader is not None and (epoch_no + 1) % valid_epoch_interval == 0:
            model.eval()
            avg_loss_valid = 0
            with torch.no_grad():
                with tqdm(valid_loader, mininterval=5.0, maxinterval=50.0) as it:
                    for batch_no, valid_batch in enumerate(it, start=1):
                        loss = model(valid_batch, is_train=0)
                        avg_loss_valid += loss.item()
                        it.set_postfix(
                            ordered_dict={
                                "valid_avg_epoch_loss": avg_loss_valid / batch_no,
                                "epoch": epoch_no,
                            },
                            refresh=False,
                        )
            if best_valid_loss > avg_loss_valid:
                best_valid_loss = avg_loss_valid
                print(
                    "\n best loss is updated to ",
                    avg_loss_valid / batch_no,
                    "at",
                    epoch_no,
                )

                if foldername != "":
                    torch.save(model.state_dict(), output_path)


def batch_nsample_pitchyaw2CPF(pitchyaw):
    B,nsample,L,K = pitchyaw.shape
    CPF = torch.ones((B, nsample, L, 3)).to(pitchyaw.device)
    CPF[:,:,:,0] = torch.tan(pitchyaw[:,:,:,1])
    CPF[:,:,:,1] = torch.tan(pitchyaw[:,:,:,0])
    CPF = F.normalize(CPF, dim=-1)
    return CPF

def batch_pitchyaw2CPF(pitchyaw):
    B,L,K = pitchyaw.shape
    CPF = torch.ones((B, L, 3)).to(pitchyaw.device)
    CPF[:,:,0] = torch.tan(pitchyaw[:,:,1])
    CPF[:,:,1] = torch.tan(pitchyaw[:,:,0])
    CPF = F.normalize(CPF, dim=-1)
    return CPF


# calculate the kl divergence
def kl_divergence(p, q):
    from math import log2
    from math import sqrt
    rel_etropies = [p[i] * log2(p[i]/q[i]) for i in range(len(p))]
    return np.sum(np.array(rel_etropies,dtype=np.float32))
 
# calculate the js divergence
def js_divergence(p, q):
    m = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, m) + 0.5 * kl_divergence(q, m)



def js_divergence_sampling( values_1, values_2,
                            bins,
                            epsilon =  0.00001,
                            iterations = 10,
                            number_per_iter = 10000,

                            random_state = 42):
    np.random.seed(random_state)
    values = []

    for iter in range(iterations):
        samples1 = values_1
        samples2 = values_2
        counts_1,_ = np.histogram(samples1, bins = bins, density=True)
        counts_1 /= np.sum(counts_1)
        counts_2,_ = np.histogram(samples2, bins = bins, density=True)
        counts_2 /= np.sum(counts_2)
        values.append(js_divergence(np.array(counts_1)  + epsilon,
                                      np.array(counts_2) + epsilon))
        
    return values    

def get_velocity_from_gaze_vectors(gaze, fps=30):
    velocities = [0]
    for i in range(len(gaze)-1):
        
        degree = np.rad2deg(np.arccos(np.clip(np.dot(gaze[i], gaze[i+1]), -1, 1)))
        #print(degree)
        velocities.append(degree*fps)
    return np.array(velocities)

def get_velocity_from_batch_gaze_vectors(gaze_batch, fps=30):
    B, L, K = gaze_batch.shape
    velocities = np.zeros((B, L))
    for b in range(B):
        gaze = gaze_batch[b].cpu().numpy()
        for i in range(L - 1):
            degree = np.rad2deg(np.arccos(np.clip(np.dot(gaze[i], gaze[i+1]), -1, 1)))
            velocities[b, i + 1] = degree * fps
    #print(velocities)
    return velocities



def evaluate_median(model, test_loader, nsample=100, foldername="", missing_ratio=0.1):

    with torch.no_grad():
        model.eval()
        error_total = 0
        error_mean_total = 0
        normalized_error_total = 0
        evalpoints_total = 0

        pred_distribution = []
        pred_distribution_median = []
        gt_distribution = []
        with tqdm(test_loader, mininterval=5.0, maxinterval=50.0) as it:
            for batch_no, test_batch in enumerate(it, start=1):
                start_time = time.time()
                output = model.evaluate(test_batch, nsample)
                elapsed = time.time() - start_time
                it.write(f"evaluate() elapsed: {elapsed:.3f} s (batch {batch_no})")

                samples, c_target, eval_points, observed_points, observed_time = output
                samples = samples.permute(0, 1, 3, 2)  # (B,nsample,L,K)
                c_target = c_target.permute(0, 2, 1)  # (B,L,K)
                #print(c_target)
                eval_points = eval_points.permute(0, 2, 1)
                observed_points = observed_points.permute(0, 2, 1)
                

                
                eval_points = eval_points.squeeze(-1)
                #print(eval_points)
                query_indices = torch.argwhere(eval_points==1)
                
                
                if samples.shape[-1] == 2:
                    gt = torch.asin(c_target)
                    gt_CPF = batch_pitchyaw2CPF(gt)

                    samples = torch.clamp(samples, -1, 1)
                    samples = torch.asin(samples)
                    
                    means = []
                    all_samples_CPF = batch_nsample_pitchyaw2CPF(samples)
                    for i in range(all_samples_CPF.shape[1]):
                        prediction = all_samples_CPF[:,i,:,:]
                        dot_product = gt_CPF * prediction
                        #print(dot_product.shape)

                        error = ((acos_safe(torch.sum(dot_product, 2)))/torch.tensor(np.pi) * 180.0)
                        #print(error[query_indices[:,0][0], query_indices[:,1][0]])
                        error = error[query_indices[:,0], query_indices[:,1]]
                        means.append(torch.mean(error).item())


                    samples = samples.median(dim=1).values
                    assert torch.sum(torch.isnan(samples))==0
                    samples_CPF = batch_pitchyaw2CPF(samples)
                    
                    pred_velcocity = get_velocity_from_batch_gaze_vectors(all_samples_CPF[:, randint(0, nsample-1), :, :])[query_indices[:,0].cpu(), query_indices[:,1].cpu()]
                    pred_distribution.append(pred_velcocity)
                    
                    pred_velcocity_median = get_velocity_from_batch_gaze_vectors(samples_CPF)[query_indices[:,0].cpu(), query_indices[:,1].cpu()]
                    pred_distribution_median.append(pred_velcocity_median)
                    
                    gt_velocity = get_velocity_from_batch_gaze_vectors(gt_CPF)[query_indices[:,0].cpu(), query_indices[:,1].cpu()]
                    
                    gt_distribution.append(gt_velocity)
                    
                    #print(gt_CPF)
                    dot_product = gt_CPF * samples_CPF
                    error = ((acos_safe(torch.sum(dot_product, 2)))/torch.tensor(np.pi) * 180.0)
                    error = error[query_indices[:,0], query_indices[:,1]]
                    error = torch.mean(error).item()
                    
                elif samples.shape[-1] == 3:
                    normalized_prediction = F.normalize(samples, dim=-1)
                    normalized_prediction = normalized_prediction.median(dim=1).values
                    dot_product = c_target * normalized_prediction
                    error = ((acos_safe(torch.sum(dot_product, 2)))/torch.tensor(np.pi) * 180.0).cpu()
                    error = error[query_indices]
                    error = torch.mean(error).item()


                #all_generated_samples.append(samples)

                error_mean_total += np.mean(means)
                error_total += error
                evalpoints_total += 1

                it.set_postfix(
                    ordered_dict={
                        "median_error_total": error_total / evalpoints_total,
                        'mean_error_total': error_mean_total / evalpoints_total,
                        "normalized_error_total": normalized_error_total / evalpoints_total,
                        "batch_no": batch_no,
                    },
                    refresh=True,
                )
            
            gt_distribution = np.concatenate(gt_distribution)
            pred_distribution = np.concatenate(pred_distribution)
            pred_distribution_median = np.concatenate(pred_distribution_median)
                
            js_all = js_divergence_sampling(pred_distribution, gt_distribution, bins=100, iterations=1, number_per_iter=len(gt_distribution))
            js_median = js_divergence_sampling(pred_distribution_median, gt_distribution, bins=100, iterations=1, number_per_iter=len(gt_distribution))


            with open(
                foldername + "/median_result_nsample" + str(nsample) + '_missing_ratio_' + str(missing_ratio) + ".pk", "wb"
            ) as f:
                pickle.dump(
                    [
                        error_total / evalpoints_total,
                        error_mean_total / evalpoints_total,
                        normalized_error_total / evalpoints_total,
                        js_all,
                        js_median
                    ],
                    f,
                )
                print("Median_Error:", error_total / evalpoints_total)
                print("Mean_Error:", error_mean_total / evalpoints_total)
                print("Normalized error:", normalized_error_total / evalpoints_total)
                print("JS divergence:", js_all)
                print("JS divergence median:", js_median)
                
    return error_total / evalpoints_total, normalized_error_total / evalpoints_total, error_mean_total / evalpoints_total, js_all, js_median





